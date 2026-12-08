"""Structured JSONL audit logger with log-injection sanitization and secret redaction."""

from __future__ import annotations

import json
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import List

from app.config import get_settings

_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]+")
_SECRET_PATTERNS = [
    (re.compile(r"(Bearer\s+)[A-Za-z0-9._\-~+/]+=*", re.I), r"\1[REDACTED]"),
    (re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{4,}\b"), "[REDACTED_JWT]"),
    (re.compile(r"\b(gsk_|sk-|hf_)[A-Za-z0-9_-]{8,}\b"), "[REDACTED_KEY]"),
    (re.compile(r"(?i)(password|secret|token|api_key)\s*[:=]\s*\S+"), r"\1=[REDACTED]"),
]


def sanitize_log_value(value: str, max_len: int = 2000) -> str:
    """Strip control characters (preventing log forging) and redact secret patterns."""
    cleaned = _CTRL_RE.sub(" ", value).strip()
    for pat, repl in _SECRET_PATTERNS:
        cleaned = pat.sub(repl, cleaned)
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len] + "...[truncated]"
    return cleaned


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
        """Append a single sanitized audit record to the JSONL audit log file."""
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "username": sanitize_log_value(username, max_len=64),
            "role": sanitize_log_value(role, max_len=32),
            "session_id": sanitize_log_value(session_id, max_len=128),
            "query": sanitize_log_value(query, max_len=2000),
            "sources": [sanitize_log_value(s, max_len=256) for s in sources],
            "status": sanitize_log_value(status, max_len=64),
            "retrieved_count": int(retrieved_count),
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
