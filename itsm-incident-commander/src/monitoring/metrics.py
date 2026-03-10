"""
metrics.py — LLMOps metrics collection and Prometheus integration.

Metric categories tracked:
  1. Operational: tickets processed, action counts, error rates.
  2. Quality:     accuracy (vs ground truth where available), hallucination rate.
  3. Reliability: SLA compliance, escalation precision.
  4. Performance: per-model latency histograms, token counts.

Prometheus integration:
  - All metrics are exposed via prometheus_client as Counter/Gauge/Histogram.
  - A metrics HTTP server starts on METRICS_PORT (default 8001).
  - If prometheus_client is unavailable, metrics degrade gracefully to in-memory dicts.

Persistent rolling buffer:
  - Last N decisions stored in-memory with a deque for the dashboard.
  - For production, replace with InfluxDB or Prometheus remote-write.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
METRICS_PORT: int = int(os.getenv("METRICS_PORT", "8001"))
ROLLING_WINDOW: int = int(os.getenv("METRICS_WINDOW", "100"))  # Last N decisions for dashboard
METRICS_LOG_FILE: str = os.getenv("METRICS_LOG_FILE", "./logs/metrics.jsonl")

# ---------------------------------------------------------------------------
# Optional Prometheus integration (graceful degradation if not installed)
# ---------------------------------------------------------------------------
try:
    from prometheus_client import Counter, Gauge, Histogram, Summary, start_http_server
    PROMETHEUS_AVAILABLE = True
    logger.info("Prometheus client available — metrics exposed on port %d", METRICS_PORT)
except ImportError:
    PROMETHEUS_AVAILABLE = False
    logger.warning("prometheus_client not installed — using in-memory metrics only.")


@dataclass
class DecisionRecord:
    """Structured record of a single agent decision."""
    ticket_id: str
    priority: str
    action_taken: str
    confidence: str
    latency_ms: float
    model_used: str
    timestamp: float
    is_correct: Optional[bool] = None       # Set when ground truth is available
    is_hallucination: Optional[bool] = None
    sla_compliant: Optional[bool] = None


class MetricsCollector:
    """
    Singleton-style metrics collector.
    Thread-safe: uses a lock for the rolling buffer.
    """

    _instance: Optional["MetricsCollector"] = None
    _lock: threading.Lock = threading.Lock()

    def __new__(cls) -> "MetricsCollector":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialised = False
        return cls._instance

    def __init__(self) -> None:
        if self._initialised:
            return
        self._initialised = True
        self._buffer: Deque[DecisionRecord] = deque(maxlen=ROLLING_WINDOW)
        self._total_processed = 0
        self._total_correct = 0
        self._total_hallucinations = 0
        self._total_escalations = 0
        self._correct_escalations = 0  # Escalations that were truly P1/P2
        self._sla_violations = 0
        self._log_path = Path(METRICS_LOG_FILE)
        self._log_path.parent.mkdir(parents=True, exist_ok=True)

        if PROMETHEUS_AVAILABLE:
            self._init_prometheus()

    def _init_prometheus(self) -> None:
        """Register Prometheus metrics. Called once at startup."""
        self._prom_tickets_total = Counter(
            "itsm_tickets_total",
            "Total tickets processed by the agent",
            ["model", "action"],
        )
        self._prom_correct_total = Counter(
            "itsm_correct_decisions_total",
            "Decisions matching ground truth",
        )
        self._prom_hallucination_total = Counter(
            "itsm_hallucinations_total",
            "Detected hallucinations",
        )
        self._prom_latency_hist = Histogram(
            "itsm_agent_latency_ms",
            "Agent decision latency in milliseconds",
            ["model"],
            buckets=[100, 250, 500, 1000, 2000, 5000, 10000],
        )
        self._prom_accuracy_gauge = Gauge(
            "itsm_rolling_accuracy",
            f"Accuracy over last {ROLLING_WINDOW} tickets",
        )
        self._prom_hallucination_rate = Gauge(
            "itsm_hallucination_rate",
            f"Hallucination rate over last {ROLLING_WINDOW} tickets",
        )
        self._prom_sla_compliance = Gauge(
            "itsm_sla_compliance_rate",
            "SLA compliance rate",
        )
        try:
            start_http_server(METRICS_PORT)
        except OSError:
            logger.warning("Could not start Prometheus metrics server on port %d", METRICS_PORT)

    # ------------------------------------------------------------------
    # Recording methods
    # ------------------------------------------------------------------

    def record_decision(self, decision: Dict[str, Any]) -> None:
        """
        Record a new agent decision. Call this after every ticket is processed.
        """
        record = DecisionRecord(
            ticket_id=decision.get("ticket_id", "unknown"),
            priority=decision.get("priority", "P3"),
            action_taken=decision.get("action_taken", "unknown"),
            confidence=decision.get("confidence", "MEDIUM"),
            latency_ms=decision.get("latency_ms", 0),
            model_used=decision.get("model_used", "unknown"),
            timestamp=decision.get("timestamp", time.time()),
            is_correct=decision.get("is_correct"),
            is_hallucination=decision.get("is_hallucination"),
            sla_compliant=decision.get("sla_compliant"),
        )

        with self._lock:
            self._buffer.append(record)
            self._total_processed += 1

            if record.is_correct is True:
                self._total_correct += 1
            if record.is_hallucination is True:
                self._total_hallucinations += 1
            if record.action_taken == "escalate_ticket":
                self._total_escalations += 1
                if record.priority in ("P1", "P2"):
                    self._correct_escalations += 1
            if record.sla_compliant is False:
                self._sla_violations += 1

        # Prometheus updates
        if PROMETHEUS_AVAILABLE:
            self._prom_tickets_total.labels(
                model=record.model_used,
                action=record.action_taken,
            ).inc()
            self._prom_latency_hist.labels(model=record.model_used).observe(record.latency_ms)
            if record.is_correct:
                self._prom_correct_total.inc()
            if record.is_hallucination:
                self._prom_hallucination_total.inc()
            # Update rolling gauges
            self._prom_accuracy_gauge.set(self.rolling_accuracy)
            self._prom_hallucination_rate.set(self.rolling_hallucination_rate)
            self._prom_sla_compliance.set(self.sla_compliance_rate)

        # Append to JSONL log for offline analysis
        self._append_to_log(record)

    def record_hallucination_check(self, ticket_id: str, is_hallucination: bool) -> None:
        """Update a previously recorded decision with hallucination check result."""
        with self._lock:
            for record in reversed(self._buffer):
                if record.ticket_id == ticket_id:
                    record.is_hallucination = is_hallucination
                    if is_hallucination:
                        self._total_hallucinations += 1
                    break

    # ------------------------------------------------------------------
    # Computed properties
    # ------------------------------------------------------------------

    @property
    def rolling_accuracy(self) -> float:
        """Accuracy over the rolling window (only counts labelled samples)."""
        with self._lock:
            labelled = [r for r in self._buffer if r.is_correct is not None]
            if not labelled:
                return 0.0
            return sum(r.is_correct for r in labelled) / len(labelled)

    @property
    def rolling_hallucination_rate(self) -> float:
        """Hallucination rate over the rolling window."""
        with self._lock:
            checked = [r for r in self._buffer if r.is_hallucination is not None]
            if not checked:
                return 0.0
            return sum(r.is_hallucination for r in checked) / len(checked)

    @property
    def escalation_precision(self) -> float:
        """
        Precision of escalation decisions: what fraction of escalated tickets
        were truly high-priority (P1/P2)?
        Incorrect escalations waste senior engineer time and inflate MTTR.
        """
        if self._total_escalations == 0:
            return 1.0
        return self._correct_escalations / self._total_escalations

    @property
    def sla_compliance_rate(self) -> float:
        """Fraction of tickets resolved within their SLA window."""
        if self._total_processed == 0:
            return 1.0
        compliant = self._total_processed - self._sla_violations
        return compliant / self._total_processed

    def get_snapshot(self) -> Dict[str, Any]:
        """Return a full metrics snapshot for the dashboard."""
        with self._lock:
            recent = list(self._buffer)
        return {
            "total_processed": self._total_processed,
            "rolling_accuracy": round(self.rolling_accuracy, 4),
            "rolling_hallucination_rate": round(self.rolling_hallucination_rate, 4),
            "escalation_precision": round(self.escalation_precision, 4),
            "sla_compliance_rate": round(self.sla_compliance_rate, 4),
            "total_escalations": self._total_escalations,
            "sla_violations": self._sla_violations,
            "recent_decisions": [
                {
                    "ticket_id": r.ticket_id,
                    "action": r.action_taken,
                    "latency_ms": r.latency_ms,
                    "model": r.model_used,
                    "correct": r.is_correct,
                    "ts": r.timestamp,
                }
                for r in recent[-20:]
            ],
        }

    def get_time_series(self, field_name: str) -> List[float]:
        """
        Extract a time-ordered list of a numeric field from the rolling buffer.
        Used by the dashboard for trend charts.
        """
        with self._lock:
            values = []
            for r in self._buffer:
                v = getattr(r, field_name, None)
                if v is not None:
                    values.append(float(v))
            return values

    def _append_to_log(self, record: DecisionRecord) -> None:
        """Append a decision record to the JSONL metrics log."""
        try:
            with open(self._log_path, "a") as f:
                f.write(json.dumps({
                    "ticket_id": record.ticket_id,
                    "action": record.action_taken,
                    "latency_ms": record.latency_ms,
                    "model": record.model_used,
                    "is_correct": record.is_correct,
                    "is_hallucination": record.is_hallucination,
                    "ts": record.timestamp,
                }) + "\n")
        except OSError as exc:
            logger.warning("Failed to write metrics log: %s", exc)
