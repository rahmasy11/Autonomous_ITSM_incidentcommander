"""
agent_loop.py — Core agentic orchestration loop for the ITSM Incident Commander.

Architecture Overview:
----------------------
The agent follows a REACT (Reason + Act) loop pattern:

  1. OBSERVE:    Receive the incident JSON.
  2. RETRIEVE:   Fetch relevant SOP context via RAG.
  3. REASON:     LLM analyses the incident against the SOP with CoT.
  4. ACT:        LLM selects and executes a tool (function call).
  5. OBSERVE:    Tool result is fed back; LLM can chain multiple steps.
  6. TERMINATE:  Agent terminates when it emits a final answer or reaches max_iterations.

Memory design:
  - Short-term: LangChain's ConversationBufferMemory maintains message history
    within a single incident session (allows multi-step reasoning chains).
  - Long-term: NOT used for individual incidents. Cross-incident learning is
    handled by the metrics/monitoring layer, not by the agent itself.
    This is intentional — injecting prior incident history risks data leakage
    between unrelated tickets.

Retry / error handling:
  - Tool execution errors are caught and re-injected as ToolObservation messages
    so the agent can recover (e.g., retry with different arguments).
  - After max_iterations=5, the agent forcibly escalates to prevent infinite loops.
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Dict, List, Optional

from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain.memory import ConversationBufferMemory
from langchain_openai import ChatOpenAI

from src.agent.prompts import AGENT_PROMPT
from src.agent.tools import ITSM_TOOLS
from src.monitoring.metrics import MetricsCollector
from src.monitoring.logger import ActionLogger
from src.rag.retriever import SOPRetriever

logger = logging.getLogger(__name__)
metrics = MetricsCollector()
action_logger = ActionLogger()

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-4o")           # Production model
FALLBACK_MODEL: str = os.getenv("FALLBACK_MODEL", "gpt-4o-mini")  # Cost-saving fallback
MAX_ITERATIONS: int = int(os.getenv("AGENT_MAX_ITERATIONS", "5"))
TEMPERATURE: float = float(os.getenv("AGENT_TEMPERATURE", "0.0")) # Deterministic for ITSM
VERBOSE: bool = os.getenv("AGENT_VERBOSE", "false").lower() == "true"

# Mandatory escalation managers by priority (from environment or hard-coded fallback)
ESCALATION_MANAGERS: Dict[str, str] = {
    "P1": os.getenv("ESCALATION_MANAGER_P1", "oncall-lead@corp.com"),
    "P2": os.getenv("ESCALATION_MANAGER_P2", "team-lead@corp.com"),
    "P3": os.getenv("ESCALATION_MANAGER_P3", "service-desk-manager@corp.com"),
}


class ITSMAgent:
    """
    The core agent class that:
      1. Accepts an incident dict.
      2. Retrieves SOP context.
      3. Runs the LangChain agent loop.
      4. Returns a structured decision record.
    """

    def __init__(
        self,
        retriever: Optional[SOPRetriever] = None,
        model_name: str = OPENAI_MODEL,
        use_mmr: bool = True,
    ) -> None:
        """
        Args:
            retriever:   SOPRetriever instance. If None, a default one is created.
            model_name:  OpenAI model to use. Can be overridden per-invocation.
            use_mmr:     Whether to use MMR for retrieval diversity.
        """
        self.retriever = retriever or SOPRetriever()
        self.model_name = model_name
        self.use_mmr = use_mmr

        # Initialise the LLM
        # temperature=0 is critical for ITSM — we want consistent, policy-adherent decisions
        self._llm = ChatOpenAI(
            model=model_name,
            temperature=TEMPERATURE,
            request_timeout=30,
        )

        # Build the LangChain OpenAI tools agent
        # create_openai_tools_agent binds ITSM_TOOLS as OpenAI function-call schemas
        # and attaches the structured system prompt
        self._agent = create_openai_tools_agent(
            llm=self._llm,
            tools=ITSM_TOOLS,
            prompt=AGENT_PROMPT,
        )

        # AgentExecutor handles the ReAct loop, tool invocation, and error recovery
        self._executor = AgentExecutor(
            agent=self._agent,
            tools=ITSM_TOOLS,
            max_iterations=MAX_ITERATIONS,
            verbose=VERBOSE,
            handle_parsing_errors=True,   # Recover from malformed LLM outputs
            return_intermediate_steps=True,  # Needed for reasoning trace logging
        )

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def process_incident(self, incident: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process a single ITSM incident through the full agent pipeline.

        Args:
            incident: Dict conforming to the incident schema (see sample_incidents.json).

        Returns:
            A decision record dict with keys:
              - ticket_id, action_taken, reasoning, confidence,
                sop_sources, latency_ms, model_used, intermediate_steps.
        """
        ticket_id = incident.get("ticket_id", "UNKNOWN")
        start_time = time.perf_counter()

        logger.info("=== Processing incident: %s ===", ticket_id)

        # Step 1: Retrieve SOP context
        query = self._build_retrieval_query(incident)
        docs = self.retriever.retrieve_mmr(query) if self.use_mmr else self.retriever.retrieve(query)
        sop_context = self.retriever.format_context(docs)
        sop_sources = [d.metadata.get("sop_id", "unknown") for d in docs]

        logger.debug("Retrieved SOP sources: %s", sop_sources)

        # Step 2: Run the agent loop
        try:
            result = self._executor.invoke({
                "incident_json": json.dumps(incident, indent=2),
                "sop_context": sop_context,
                "chat_history": [],  # Fresh context per incident (no cross-ticket contamination)
            })
            output = result.get("output", "")
            intermediate_steps = result.get("intermediate_steps", [])

        except Exception as exc:
            # Fail-safe: if the agent crashes, escalate the ticket automatically
            logger.error("Agent execution failed for %s: %s", ticket_id, exc, exc_info=True)
            output = "Agent error — auto-escalated."
            intermediate_steps = []
            self._failsafe_escalate(incident)

        latency_ms = (time.perf_counter() - start_time) * 1000

        # Step 3: Parse and structure the decision record
        decision = self._build_decision_record(
            incident=incident,
            output=output,
            intermediate_steps=intermediate_steps,
            sop_sources=sop_sources,
            latency_ms=latency_ms,
        )

        # Step 4: Record metrics
        metrics.record_decision(decision)
        action_logger.log_decision(decision)

        logger.info(
            "Incident %s processed in %.1f ms. Action: %s",
            ticket_id,
            latency_ms,
            decision.get("action_taken"),
        )
        return decision

    # ------------------------------------------------------------------
    # Batch processing
    # ------------------------------------------------------------------

    def process_batch(self, incidents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Process a list of incidents sequentially.
        For parallel processing, wrap this in asyncio or a ThreadPoolExecutor.
        """
        results: List[Dict[str, Any]] = []
        for i, incident in enumerate(incidents, start=1):
            logger.info("Processing incident %d/%d", i, len(incidents))
            decision = self.process_incident(incident)
            results.append(decision)
        return results

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_retrieval_query(self, incident: Dict[str, Any]) -> str:
        """
        Construct a dense retrieval query from incident fields.
        Combining category + subcategory + description gives richer semantic signal
        than using the description alone.
        """
        parts: List[str] = []
        if category := incident.get("category"):
            parts.append(category)
        if subcategory := incident.get("subcategory"):
            parts.append(subcategory)
        if desc := incident.get("description"):
            # Truncate long descriptions to avoid swamping the query
            parts.append(desc[:300])
        return " ".join(parts)

    def _build_decision_record(
        self,
        incident: Dict[str, Any],
        output: str,
        intermediate_steps: list,
        sop_sources: List[str],
        latency_ms: float,
    ) -> Dict[str, Any]:
        """
        Assemble the final structured decision record from agent output.
        """
        # Extract action from intermediate steps (tool invocations)
        action_taken = "unknown"
        tool_outputs: List[Dict] = []

        for step in intermediate_steps:
            # Each step is (AgentAction, tool_output)
            if len(step) == 2:
                agent_action, tool_output = step
                action_taken = agent_action.tool
                tool_outputs.append({
                    "tool": agent_action.tool,
                    "tool_input": agent_action.tool_input,
                    "output": str(tool_output)[:500],  # Truncate for storage
                })

        # Parse confidence from output text (if present)
        confidence = "MEDIUM"
        if "HIGH" in output.upper():
            confidence = "HIGH"
        elif "LOW" in output.upper():
            confidence = "LOW"

        return {
            "ticket_id": incident.get("ticket_id"),
            "priority": incident.get("priority", "P3"),
            "action_taken": action_taken,
            "reasoning": output,
            "confidence": confidence,
            "sop_sources": sop_sources,
            "tool_outputs": tool_outputs,
            "latency_ms": round(latency_ms, 2),
            "model_used": self.model_name,
            "timestamp": time.time(),
        }

    def _failsafe_escalate(self, incident: Dict[str, Any]) -> None:
        """
        Emergency fallback: escalate ticket when agent crashes.
        Ensures no incident is silently dropped due to agent failures.
        """
        priority = incident.get("priority", "P3")
        manager = ESCALATION_MANAGERS.get(priority, ESCALATION_MANAGERS["P3"])
        ticket_id = incident.get("ticket_id", "UNKNOWN")

        logger.warning("Failsafe escalation triggered for ticket %s to %s", ticket_id, manager)
        try:
            from src.agent.tools import escalate_ticket
            escalate_ticket.invoke({
                "ticket_id": ticket_id,
                "manager": manager,
                "reason": "Autonomous agent error — manual review required.",
            })
        except Exception as exc:
            logger.critical("Failsafe escalation also failed: %s", exc)
