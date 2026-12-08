"""Structured JSONL audit logger for every FinBot query and access decision."""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import List

from app.config import get_settings


class AuditLogger:
    """Thread-safe JSON Lines audit logger."""

    def __init__(self, log_path: Path | None = None) -> None:
        settings = get_settings()
        self.log_path = log_path or settings.resolve_path(settings.audit_log_path)
        self._lock = threading.Lock()

    def log_event(
        self,
        *,
        username: str,
        role: str,
        session_id: str,
        query: str,
        sources: List[str],
        status: str,
        retrieved_count: int,
    ) -> None:
        """Append a single audit record to the JSONL audit log file."""
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "username": username,
            "role": role,
            "session_id": session_id,
            "query": query,
            "sources": sources,
            "status": status,
            "retrieved_count": retrieved_count,
        }
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, ensure_ascii=False)
        with self._lock:
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")


_audit_logger: AuditLogger | None = None


def get_audit_logger() -> AuditLogger:
    """Return singleton AuditLogger instance."""
    global _audit_logger
    if _audit_logger is None:
        _audit_logger = AuditLogger()
    return _audit_logger
