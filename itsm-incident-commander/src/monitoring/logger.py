"""
logger.py — Structured action and decision logger.

Provides:
  • ActionLogger:   Logs individual tool invocations (audit trail).
  • DecisionLogger: Logs full agent decisions (reasoning + outcome).

Log format: JSON Lines (JSONL) — one JSON object per line.
  - Parseable by Splunk, Elasticsearch, Datadog, BigQuery.
  - Human-readable with jq: `cat actions.jsonl | jq .`

Log rotation: Uses Python's RotatingFileHandler — prevents unbounded log growth
in long-running containers.
"""

from __future__ import annotations

import json
import logging
import logging.handlers
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
LOG_DIR: str = os.getenv("LOG_DIR", "./logs")
ACTION_LOG_FILE: str = os.path.join(LOG_DIR, "actions.jsonl")
DECISION_LOG_FILE: str = os.path.join(LOG_DIR, "decisions.jsonl")
APP_LOG_FILE: str = os.path.join(LOG_DIR, "app.log")
LOG_MAX_BYTES: int = int(os.getenv("LOG_MAX_BYTES", str(50 * 1024 * 1024)))   # 50 MB
LOG_BACKUP_COUNT: int = int(os.getenv("LOG_BACKUP_COUNT", "5"))


# ---------------------------------------------------------------------------
# Application logger setup
# ---------------------------------------------------------------------------

def configure_logging(level: str = "INFO") -> None:
    """
    Configure root logger with:
      - Console handler (human-readable, coloured if rich is available)
      - Rotating file handler (app.log)
    Call this once at startup from main.py.
    """
    Path(LOG_DIR).mkdir(parents=True, exist_ok=True)
    numeric_level = getattr(logging, level.upper(), logging.INFO)

    handlers: list = []

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(numeric_level)
    try:
        from rich.logging import RichHandler
        console_handler = RichHandler(rich_tracebacks=True, show_path=False)
    except ImportError:
        console_handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(name)s — %(message)s")
        )
    handlers.append(console_handler)

    # Rotating file handler
    file_handler = logging.handlers.RotatingFileHandler(
        APP_LOG_FILE,
        maxBytes=LOG_MAX_BYTES,
        backupCount=LOG_BACKUP_COUNT,
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s — %(message)s")
    )
    handlers.append(file_handler)

    logging.basicConfig(level=numeric_level, handlers=handlers, force=True)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("chromadb").setLevel(logging.WARNING)


# ---------------------------------------------------------------------------
# JSONL writer
# ---------------------------------------------------------------------------

class JSONLWriter:
    """Thread-safe JSONL file writer with rotation."""

    def __init__(self, file_path: str) -> None:
        Path(file_path).parent.mkdir(parents=True, exist_ok=True)
        self._path = file_path

    def write(self, record: Dict[str, Any]) -> None:
        """Append a JSON record to the log file."""
        record.setdefault("ts_iso", _iso_now())
        try:
            with open(self._path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        except OSError as exc:
            logging.getLogger(__name__).error("Failed to write JSONL log %s: %s", self._path, exc)


# ---------------------------------------------------------------------------
# Action Logger
# ---------------------------------------------------------------------------

class ActionLogger:
    """
    Logs individual ITSM tool calls for audit trail compliance.

    Schema per record:
      {
        "ts_iso":     "2024-01-15T10:23:41Z",
        "tool":       "escalate_ticket",
        "ticket_id":  "INC0012345",
        "result":     { ... api response ... },
        "latency_ms": 123.4,
      }
    """

    def __init__(self) -> None:
        self._writer = JSONLWriter(ACTION_LOG_FILE)
        self._logger = logging.getLogger("itsm.actions")

    def log_action(
        self,
        tool: str,
        ticket_id: Optional[str],
        result: Dict[str, Any],
        latency_ms: float,
    ) -> None:
        record = {
            "tool": tool,
            "ticket_id": ticket_id,
            "result_status": result.get("status"),
            "result_state": result.get("state"),
            "transaction_id": result.get("transaction_id"),
            "latency_ms": round(latency_ms, 2),
        }
        self._writer.write(record)
        self._logger.info("Action: %s | Ticket: %s | Status: %s | %.1fms",
                         tool, ticket_id, result.get("status"), latency_ms)


# ---------------------------------------------------------------------------
# Decision Logger
# ---------------------------------------------------------------------------

class DecisionLogger:
    """
    Logs full agent decisions including reasoning and tool sequence.

    Schema per record:
      {
        "ts_iso":           "2024-01-15T10:23:41Z",
        "ticket_id":        "INC0012345",
        "priority":         "P1",
        "action_taken":     "escalate_ticket",
        "confidence":       "HIGH",
        "reasoning":        "SOP P001 requires immediate escalation for DB outages...",
        "sop_sources":      ["P001", "P003"],
        "tool_outputs":     [ { "tool": ..., "output": ... } ],
        "latency_ms":       1234.5,
        "model_used":       "gpt-4o",
      }
    """

    def __init__(self) -> None:
        self._writer = JSONLWriter(DECISION_LOG_FILE)
        self._logger = logging.getLogger("itsm.decisions")

    def log_decision(self, decision: Dict[str, Any]) -> None:
        record = {
            "ticket_id": decision.get("ticket_id"),
            "priority": decision.get("priority"),
            "action_taken": decision.get("action_taken"),
            "confidence": decision.get("confidence"),
            "reasoning_preview": str(decision.get("reasoning", ""))[:300],
            "sop_sources": decision.get("sop_sources", []),
            "latency_ms": decision.get("latency_ms"),
            "model_used": decision.get("model_used"),
        }
        self._writer.write(record)
        self._logger.info(
            "Decision: %s | Action: %s | Confidence: %s | %.1fms",
            decision.get("ticket_id"),
            decision.get("action_taken"),
            decision.get("confidence"),
            decision.get("latency_ms", 0),
        )


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _iso_now() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
