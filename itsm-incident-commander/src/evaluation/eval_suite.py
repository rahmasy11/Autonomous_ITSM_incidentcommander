"""
eval_suite.py — ITSM agent evaluation using DeepEval.

Metrics evaluated:
  1. Faithfulness:       Does the agent's reasoning faithfully reflect the SOP context?
     (DeepEval FaithfulnessMetric — checks each claim in the response against context)

  2. Answer Relevancy:   Is the chosen action relevant to the incident?
     (DeepEval AnswerRelevancyMetric — checks if the response addresses the input)

  3. Hallucination:      Does the response contain claims NOT in the SOP context?
     (DeepEval HallucinationMetric — maps to our hallucination_rate metric)

  4. Accuracy:           Does the predicted action match the ground truth?
     (Custom metric — straightforward string comparison)

  5. SLA Compliance:     Was the correct escalation made within priority window?
     (Custom metric — business logic evaluation)

Output:
  - Console table via rich
  - JSON report saved to ./evaluation/eval_results.json
  - Updates MetricsCollector with hallucination flags
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# DeepEval import with graceful degradation
try:
    from deepeval import evaluate
    from deepeval.metrics import (
        AnswerRelevancyMetric,
        FaithfulnessMetric,
        HallucinationMetric,
    )
    from deepeval.test_case import LLMTestCase
    DEEPEVAL_AVAILABLE = True
except ImportError:
    DEEPEVAL_AVAILABLE = False
    logger.warning("deepeval not installed — using basic evaluation fallback.")

from src.monitoring.metrics import MetricsCollector

EVAL_OUTPUT_FILE: str = os.getenv("EVAL_OUTPUT_FILE", "./evaluation/eval_results.json")
EVAL_MODEL: str = os.getenv("EVAL_MODEL", "gpt-4o-mini")   # Cheaper model for evaluation


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class EvalSample:
    """One evaluation sample with input, expected output, and context."""
    incident: Dict[str, Any]
    expected_action: str
    agent_response: str
    sop_context: str
    sop_sources: List[str] = field(default_factory=list)
    ticket_id: str = ""
    latency_ms: float = 0.0


@dataclass
class EvalResult:
    """Per-sample evaluation result."""
    ticket_id: str
    expected_action: str
    predicted_action: str
    is_correct: bool
    faithfulness_score: Optional[float] = None
    relevancy_score: Optional[float] = None
    hallucination_score: Optional[float] = None
    is_hallucination: bool = False
    sla_compliant: Optional[bool] = None


# ---------------------------------------------------------------------------
# Custom metrics
# ---------------------------------------------------------------------------

def evaluate_action_accuracy(expected: str, predicted: str) -> bool:
    """
    Exact match on normalised action name.
    Normalisation handles common LLM variations like "close the ticket" → "close_ticket".
    """
    normalise_map = {
        "close": "close_ticket",
        "close ticket": "close_ticket",
        "update": "update_ticket",
        "update ticket": "update_ticket",
        "escalate": "escalate_ticket",
        "escalate ticket": "escalate_ticket",
        "notify": "notify_manager",
        "notify manager": "notify_manager",
    }
    pred_clean = predicted.lower().strip().replace("-", "_")
    pred_clean = normalise_map.get(pred_clean, pred_clean)
    return pred_clean == expected.lower().strip()


def evaluate_sla_compliance(incident: Dict[str, Any], action_taken: str, latency_ms: float) -> bool:
    """
    Determine if the agent responded within the SLA window for the incident priority.

    SLA thresholds for AGENT RESPONSE TIME (not full resolution):
      P1: respond within 2 minutes (120,000 ms)
      P2: respond within 5 minutes
      P3: respond within 15 minutes
      P4: respond within 30 minutes
    """
    SLA_THRESHOLDS: Dict[str, int] = {
        "P1": 120_000,
        "P2": 300_000,
        "P3": 900_000,
        "P4": 1_800_000,
    }
    priority = incident.get("priority", "P3")
    threshold = SLA_THRESHOLDS.get(priority, SLA_THRESHOLDS["P3"])
    return latency_ms <= threshold


# ---------------------------------------------------------------------------
# Main Evaluator
# ---------------------------------------------------------------------------

class ITSMEvaluator:
    """
    Runs the full evaluation suite on a list of EvalSamples.
    """

    def __init__(self) -> None:
        self.metrics_collector = MetricsCollector()

        if DEEPEVAL_AVAILABLE:
            # Initialise DeepEval metrics
            self._faithfulness = FaithfulnessMetric(
                threshold=0.7,
                model=EVAL_MODEL,
                include_reason=True,
            )
            self._relevancy = AnswerRelevancyMetric(
                threshold=0.7,
                model=EVAL_MODEL,
                include_reason=True,
            )
            self._hallucination = HallucinationMetric(
                threshold=0.5,
                model=EVAL_MODEL,
                include_reason=True,
            )

    def evaluate_batch(self, samples: List[EvalSample]) -> List[EvalResult]:
        """
        Evaluate all samples and return structured results.
        """
        results: List[EvalResult] = []

        for i, sample in enumerate(samples):
            logger.info("Evaluating sample %d/%d: %s", i + 1, len(samples), sample.ticket_id)

            result = EvalResult(
                ticket_id=sample.ticket_id,
                expected_action=sample.expected_action,
                predicted_action=self._extract_action(sample.agent_response),
                is_correct=False,
            )

            # Accuracy
            result.is_correct = evaluate_action_accuracy(
                sample.expected_action, result.predicted_action
            )

            # SLA compliance
            result.sla_compliant = evaluate_sla_compliance(
                sample.incident, result.predicted_action, sample.latency_ms
            )

            # DeepEval metrics (if available)
            if DEEPEVAL_AVAILABLE:
                deepeval_result = self._run_deepeval(sample)
                result.faithfulness_score = deepeval_result.get("faithfulness")
                result.relevancy_score = deepeval_result.get("relevancy")
                result.hallucination_score = deepeval_result.get("hallucination")
                result.is_hallucination = (
                    result.hallucination_score is not None
                    and result.hallucination_score > 0.5
                )
            else:
                # Simple heuristic fallback: flag if response contains numbers not in context
                result.is_hallucination = self._heuristic_hallucination_check(
                    sample.agent_response, sample.sop_context
                )

            # Update monitoring metrics
            self.metrics_collector.record_hallucination_check(
                sample.ticket_id, result.is_hallucination
            )

            results.append(result)
            logger.debug(
                "Sample %s: correct=%s, hallucination=%s",
                sample.ticket_id,
                result.is_correct,
                result.is_hallucination,
            )

        return results

    def _run_deepeval(self, sample: EvalSample) -> Dict[str, Optional[float]]:
        """Run DeepEval metrics on a single sample."""
        scores: Dict[str, Optional[float]] = {}
        try:
            test_case = LLMTestCase(
                input=json.dumps(sample.incident),
                actual_output=sample.agent_response,
                expected_output=sample.expected_action,
                retrieval_context=[sample.sop_context],
            )
            # Run each metric individually to capture partial failures
            for metric_name, metric in [
                ("faithfulness", self._faithfulness),
                ("relevancy", self._relevancy),
                ("hallucination", self._hallucination),
            ]:
                try:
                    metric.measure(test_case)
                    scores[metric_name] = metric.score
                except Exception as exc:
                    logger.warning("DeepEval %s metric failed: %s", metric_name, exc)
                    scores[metric_name] = None
        except Exception as exc:
            logger.error("DeepEval test case construction failed: %s", exc)
        return scores

    def _extract_action(self, response: str) -> str:
        """Extract action name from agent response text."""
        actions = ["close_ticket", "update_ticket", "escalate_ticket", "notify_manager"]
        response_lower = response.lower()
        for action in actions:
            if action in response_lower or action.replace("_", " ") in response_lower:
                return action
        return "unknown"

    def _heuristic_hallucination_check(self, response: str, context: str) -> bool:
        """
        Fallback hallucination detection when DeepEval is unavailable.
        Flags responses that reference SOP numbers not present in retrieved context.
        This is a coarse proxy — use DeepEval for production quality.
        """
        import re
        # Extract SOP references like "SOP-001", "P1", "Section 3.2" from response
        sop_refs = re.findall(r"\b(?:SOP|P|Section)[\s-]?\d+\b", response, re.IGNORECASE)
        for ref in sop_refs:
            if ref not in context:
                return True
        return False

    def generate_report(self, results: List[EvalResult]) -> Dict[str, Any]:
        """Aggregate evaluation results into a summary report."""
        if not results:
            return {}

        total = len(results)
        correct = sum(r.is_correct for r in results)
        hallucinations = sum(r.is_hallucination for r in results)
        sla_checked = [r for r in results if r.sla_compliant is not None]

        faithfulness_scores = [r.faithfulness_score for r in results if r.faithfulness_score is not None]
        relevancy_scores = [r.relevancy_score for r in results if r.relevancy_score is not None]

        report = {
            "total_evaluated": total,
            "accuracy": round(correct / total, 4),
            "hallucination_rate": round(hallucinations / total, 4),
            "sla_compliance": round(sum(r.sla_compliant for r in sla_checked) / len(sla_checked), 4) if sla_checked else None,
            "avg_faithfulness": round(sum(faithfulness_scores) / len(faithfulness_scores), 4) if faithfulness_scores else None,
            "avg_relevancy": round(sum(relevancy_scores) / len(relevancy_scores), 4) if relevancy_scores else None,
            "per_action_accuracy": self._per_action_accuracy(results),
            "deepeval_available": DEEPEVAL_AVAILABLE,
        }
        return report

    def _per_action_accuracy(self, results: List[EvalResult]) -> Dict[str, float]:
        """Accuracy broken down by expected action type."""
        from collections import defaultdict
        by_action: Dict[str, List[bool]] = defaultdict(list)
        for r in results:
            by_action[r.expected_action].append(r.is_correct)
        return {
            action: round(sum(vals) / len(vals), 4)
            for action, vals in by_action.items()
        }

    def save_report(self, report: Dict[str, Any], path: str = EVAL_OUTPUT_FILE) -> None:
        """Save the evaluation report as JSON."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(report, f, indent=2)
        logger.info("Evaluation report saved to %s", path)

    def print_report(self, report: Dict[str, Any]) -> None:
        """Print a formatted summary to stdout."""
        print("\n" + "═" * 55)
        print("  ITSM AGENT EVALUATION REPORT")
        print("═" * 55)
        print(f"  Total evaluated:      {report.get('total_evaluated', 0)}")
        print(f"  Accuracy:             {report.get('accuracy', 0)*100:.1f}%")
        print(f"  Hallucination rate:   {report.get('hallucination_rate', 0)*100:.1f}%")
        sla = report.get("sla_compliance")
        print(f"  SLA compliance:       {sla*100:.1f}%" if sla else "  SLA compliance:       N/A")
        ff = report.get("avg_faithfulness")
        print(f"  Avg faithfulness:     {ff:.3f}" if ff else "  Avg faithfulness:     N/A (DeepEval unavailable)")
        rel = report.get("avg_relevancy")
        print(f"  Avg relevancy:        {rel:.3f}" if rel else "  Avg relevancy:        N/A")
        print("\n  Per-action accuracy:")
        for action, acc in report.get("per_action_accuracy", {}).items():
            print(f"    {action:<22} {acc*100:.1f}%")
        print("═" * 55 + "\n")
