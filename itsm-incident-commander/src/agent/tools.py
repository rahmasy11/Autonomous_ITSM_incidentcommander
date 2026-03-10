"""
tools.py — ITSM API tool definitions for LangChain function-calling agent.

Design rationale:
  • Each tool is a @tool-decorated function following LangChain's StructuredTool
    pattern. This means the agent receives a structured JSON schema for each tool,
    enabling the LLM to precisely specify arguments.
  • Tools are intentionally thin wrappers around mock API calls so they can be
    swapped for real ServiceNow / Jira API clients by changing one import.
  • All tools return structured dicts (not strings) so the monitoring layer can
    parse results without regex.
  • Every tool call is logged to the structured logger for audit trail compliance.
"""

from __future__ import annotations

import logging
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict

from langchain.tools import tool

from src.monitoring.logger import ActionLogger

logger = logging.getLogger(__name__)
action_logger = ActionLogger()

# ---------------------------------------------------------------------------
# Mock ITSM API client
# Swap this class for a real HTTP client (requests / httpx) against ServiceNow
# REST API: https://docs.servicenow.com/api-reference/
# ---------------------------------------------------------------------------

class MockITSMClient:
    """
    Simulates an ITSM REST API.
    In production, replace with:
      from src.integrations.servicenow_client import ServiceNowClient as MockITSMClient
    """

    BASE_URL: str = "https://mock-itsm.internal/api/v2"

    def close_ticket(self, ticket_id: str, resolution_note: str) -> Dict[str, Any]:
        logger.info("[MOCK API] Closing ticket %s", ticket_id)
        return {
            "status": "success",
            "ticket_id": ticket_id,
            "state": "closed",
            "resolution_note": resolution_note,
            "closed_at": datetime.now(timezone.utc).isoformat(),
            "transaction_id": str(uuid.uuid4()),
        }

    def update_ticket(self, ticket_id: str, note: str) -> Dict[str, Any]:
        logger.info("[MOCK API] Updating ticket %s", ticket_id)
        return {
            "status": "success",
            "ticket_id": ticket_id,
            "state": "in_progress",
            "note_added": note,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "transaction_id": str(uuid.uuid4()),
        }

    def escalate_ticket(self, ticket_id: str, manager: str, reason: str) -> Dict[str, Any]:
        logger.info("[MOCK API] Escalating ticket %s to %s", ticket_id, manager)
        return {
            "status": "success",
            "ticket_id": ticket_id,
            "state": "escalated",
            "assigned_to": manager,
            "escalation_reason": reason,
            "escalated_at": datetime.now(timezone.utc).isoformat(),
            "transaction_id": str(uuid.uuid4()),
        }

    def notify_manager(self, manager: str, message: str, channel: str = "email") -> Dict[str, Any]:
        logger.info("[MOCK API] Notifying manager %s via %s", manager, channel)
        return {
            "status": "success",
            "recipient": manager,
            "channel": channel,
            "message_preview": message[:120],
            "sent_at": datetime.now(timezone.utc).isoformat(),
            "notification_id": str(uuid.uuid4()),
        }


# Singleton client — instantiated once per process
_client = MockITSMClient()


# ---------------------------------------------------------------------------
# LangChain Tool Definitions
# ---------------------------------------------------------------------------

@tool
def close_ticket(ticket_id: str, resolution_note: str = "") -> Dict[str, Any]:
    """
    Close an ITSM incident ticket.

    Use this when:
      - The incident has been fully resolved.
      - A root cause has been identified and remediated.
      - SOP guidance confirms the issue type is self-resolving.

    Args:
        ticket_id:        The unique identifier of the incident (e.g. "INC0012345").
        resolution_note:  Human-readable explanation of how the issue was resolved.

    Returns:
        API response dict with state='closed' and a transaction_id for audit.
    """
    start = time.perf_counter()
    result = _client.close_ticket(ticket_id, resolution_note)
    latency_ms = (time.perf_counter() - start) * 1000

    action_logger.log_action(
        tool="close_ticket",
        ticket_id=ticket_id,
        result=result,
        latency_ms=latency_ms,
    )
    return result


@tool
def update_ticket(ticket_id: str, note: str) -> Dict[str, Any]:
    """
    Add a progress note to an open ITSM ticket without changing its state.

    Use this when:
      - Investigation is ongoing and findings need to be documented.
      - An automated remediation step has been attempted.
      - Additional information has been gathered that may help resolution.

    Args:
        ticket_id:  The unique identifier of the incident.
        note:       The update note to append to the ticket's activity log.

    Returns:
        API response dict confirming the note was added.
    """
    start = time.perf_counter()
    result = _client.update_ticket(ticket_id, note)
    latency_ms = (time.perf_counter() - start) * 1000

    action_logger.log_action(
        tool="update_ticket",
        ticket_id=ticket_id,
        result=result,
        latency_ms=latency_ms,
    )
    return result


@tool
def escalate_ticket(ticket_id: str, manager: str, reason: str) -> Dict[str, Any]:
    """
    Escalate an ITSM incident to a senior engineer or manager.

    Use this when:
      - The incident severity is P1 or P2.
      - SLA breach is imminent (< 30 minutes remaining).
      - The issue requires expertise beyond L1/L2 support.
      - Multiple failed automated remediation attempts.

    Args:
        ticket_id:  The unique identifier of the incident.
        manager:    Name or email of the escalation target (e.g. "jane.doe@corp.com").
        reason:     Clear justification for escalation.

    Returns:
        API response dict with state='escalated' and assigned_to set to manager.
    """
    start = time.perf_counter()
    result = _client.escalate_ticket(ticket_id, manager, reason)
    latency_ms = (time.perf_counter() - start) * 1000

    action_logger.log_action(
        tool="escalate_ticket",
        ticket_id=ticket_id,
        result=result,
        latency_ms=latency_ms,
    )
    return result


@tool
def notify_manager(manager: str, message: str, channel: str = "email") -> Dict[str, Any]:
    """
    Send an out-of-band notification to a manager without escalating the ticket.

    Use this when:
      - A high-visibility incident requires manager awareness but not action.
      - An SLA is approaching and the manager should be informed proactively.
      - An automated resolution succeeded but notification policy requires manager sign-off.

    Args:
        manager:  Manager's email or Slack handle (e.g. "@jane.doe").
        message:  Notification body — keep concise and actionable.
        channel:  Delivery channel: "email" | "slack" | "pagerduty". Default: "email".

    Returns:
        API response dict with notification_id and sent_at timestamp.
    """
    start = time.perf_counter()
    result = _client.notify_manager(manager, message, channel)
    latency_ms = (time.perf_counter() - start) * 1000

    action_logger.log_action(
        tool="notify_manager",
        ticket_id=None,
        result=result,
        latency_ms=latency_ms,
    )
    return result


# ---------------------------------------------------------------------------
# Tool registry — used by agent_loop.py to bind tools to the agent
# ---------------------------------------------------------------------------
ITSM_TOOLS = [close_ticket, update_ticket, escalate_ticket, notify_manager]
