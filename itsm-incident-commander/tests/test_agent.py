"""
tests/test_agent.py — Unit tests for the ITSM agent pipeline.
"""

from __future__ import annotations

import json
import unittest
from unittest.mock import MagicMock, patch

from src.agent.tools import (
    MockITSMClient,
    ITSM_TOOLS,
)
from src.evaluation.eval_suite import (
    evaluate_action_accuracy,
    evaluate_sla_compliance,
    ITSMEvaluator,
    EvalSample,
)
from src.rag.datapipe import SemanticChunker, text_to_documents
from src.monitoring.metrics import MetricsCollector


class TestSemanticChunker(unittest.TestCase):
    """Tests for the semantic chunking pipeline."""

    def setUp(self) -> None:
        self.chunker = SemanticChunker(chunk_size=200, chunk_overlap=30)

    def test_splits_multi_paragraph_text(self) -> None:
        text = "First paragraph about database outages.\n\nSecond paragraph about network issues.\n\nThird paragraph about security incidents."
        chunks = self.chunker._split_text(text)
        self.assertGreater(len(chunks), 1)

    def test_single_paragraph_returns_single_chunk(self) -> None:
        text = "This is a single paragraph about an incident."
        chunks = self.chunker._split_text(text)
        self.assertGreaterEqual(len(chunks), 1)

    def test_text_to_documents_returns_documents(self) -> None:
        docs = text_to_documents("Hello world\n\nSecond paragraph.", source="test")
        self.assertGreater(len(docs), 0)
        for doc in docs:
            self.assertIn("source", doc.metadata)
            self.assertEqual(doc.metadata["source"], "test")

    def test_chunk_metadata_has_chunk_index(self) -> None:
        from langchain.schema import Document
        docs = [Document(page_content="Para one.\n\nPara two.\n\nPara three.")]
        chunks = self.chunker.split_documents(docs)
        for chunk in chunks:
            self.assertIn("chunk_index", chunk.metadata)
            self.assertIn("chunk_total", chunk.metadata)


class TestMockITSMClient(unittest.TestCase):
    """Tests for the mock ITSM API client."""

    def setUp(self) -> None:
        self.client = MockITSMClient()

    def test_close_ticket_returns_success(self) -> None:
        result = self.client.close_ticket("INC0001", "Resolved by restart.")
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["state"], "closed")
        self.assertEqual(result["ticket_id"], "INC0001")
        self.assertIn("transaction_id", result)

    def test_update_ticket_returns_in_progress(self) -> None:
        result = self.client.update_ticket("INC0002", "Investigation in progress.")
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["state"], "in_progress")

    def test_escalate_ticket_sets_assigned_to(self) -> None:
        result = self.client.escalate_ticket("INC0003", "manager@corp.com", "P1 breach risk")
        self.assertEqual(result["state"], "escalated")
        self.assertEqual(result["assigned_to"], "manager@corp.com")

    def test_notify_manager_returns_notification_id(self) -> None:
        result = self.client.notify_manager("manager@corp.com", "Test notification", "email")
        self.assertEqual(result["status"], "success")
        self.assertIn("notification_id", result)


class TestActionAccuracy(unittest.TestCase):
    """Tests for action accuracy evaluation."""

    def test_exact_match_returns_true(self) -> None:
        self.assertTrue(evaluate_action_accuracy("close_ticket", "close_ticket"))

    def test_normalised_match_returns_true(self) -> None:
        self.assertTrue(evaluate_action_accuracy("close_ticket", "close ticket"))
        self.assertTrue(evaluate_action_accuracy("escalate_ticket", "escalate"))

    def test_mismatch_returns_false(self) -> None:
        self.assertFalse(evaluate_action_accuracy("close_ticket", "escalate_ticket"))

    def test_unknown_action_returns_false(self) -> None:
        self.assertFalse(evaluate_action_accuracy("close_ticket", "unknown"))


class TestSLACompliance(unittest.TestCase):
    """Tests for SLA compliance evaluation."""

    def test_p1_within_sla(self) -> None:
        incident = {"priority": "P1"}
        self.assertTrue(evaluate_sla_compliance(incident, "escalate_ticket", 90_000))

    def test_p1_breaches_sla(self) -> None:
        incident = {"priority": "P1"}
        self.assertFalse(evaluate_sla_compliance(incident, "escalate_ticket", 130_000))

    def test_p4_within_sla(self) -> None:
        incident = {"priority": "P4"}
        self.assertTrue(evaluate_sla_compliance(incident, "close_ticket", 1_700_000))

    def test_unknown_priority_defaults_to_p3(self) -> None:
        incident = {}
        self.assertTrue(evaluate_sla_compliance(incident, "update_ticket", 800_000))


class TestMetricsCollector(unittest.TestCase):
    """Tests for the metrics collector."""

    def test_records_decision(self) -> None:
        collector = MetricsCollector()
        initial_count = collector._total_processed
        collector.record_decision({
            "ticket_id": "TEST001",
            "priority": "P2",
            "action_taken": "escalate_ticket",
            "confidence": "HIGH",
            "latency_ms": 500,
            "model_used": "test-model",
        })
        self.assertEqual(collector._total_processed, initial_count + 1)

    def test_rolling_accuracy_with_labels(self) -> None:
        collector = MetricsCollector()
        collector.record_decision({
            "ticket_id": "T001",
            "priority": "P1",
            "action_taken": "escalate_ticket",
            "confidence": "HIGH",
            "latency_ms": 400,
            "model_used": "test",
            "is_correct": True,
        })
        self.assertGreater(collector.rolling_accuracy, 0)

    def test_escalation_precision_all_correct(self) -> None:
        collector = MetricsCollector()
        collector._total_escalations = 10
        collector._correct_escalations = 10
        self.assertAlmostEqual(collector.escalation_precision, 1.0)

    def test_get_snapshot_returns_required_keys(self) -> None:
        collector = MetricsCollector()
        snapshot = collector.get_snapshot()
        for key in ["total_processed", "rolling_accuracy", "hallucination_rate", "escalation_precision"]:
            self.assertIn(key, snapshot)


class TestITSMEvaluator(unittest.TestCase):
    """Tests for the evaluation suite."""

    def test_evaluate_batch_returns_results(self) -> None:
        evaluator = ITSMEvaluator()
        samples = [
            EvalSample(
                incident={"ticket_id": "T001", "priority": "P1"},
                expected_action="escalate_ticket",
                agent_response="ACTION: escalate_ticket — P1 database outage.",
                sop_context="SOP: Escalate P1 incidents immediately.",
                ticket_id="T001",
                latency_ms=500,
            ),
            EvalSample(
                incident={"ticket_id": "T002", "priority": "P4"},
                expected_action="close_ticket",
                agent_response="ACTION: close_ticket — Printer replaced, resolved.",
                sop_context="SOP: Close after hardware replacement.",
                ticket_id="T002",
                latency_ms=300,
            ),
        ]
        results = evaluator.evaluate_batch(samples)
        self.assertEqual(len(results), 2)
        self.assertTrue(results[0].is_correct)   # escalate matched
        self.assertTrue(results[1].is_correct)   # close matched

    def test_generate_report_has_accuracy(self) -> None:
        from src.evaluation.eval_suite import EvalResult
        evaluator = ITSMEvaluator()
        results = [
            EvalResult("T001", "close_ticket", "close_ticket", is_correct=True),
            EvalResult("T002", "escalate_ticket", "update_ticket", is_correct=False),
        ]
        report = evaluator.generate_report(results)
        self.assertAlmostEqual(report["accuracy"], 0.5)
        self.assertEqual(report["total_evaluated"], 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
