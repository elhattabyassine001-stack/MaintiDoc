"""Structured JSON logging helper with secret redaction for MaintiDoc services."""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any

from .security import redact_secrets


class JsonFormatter(logging.Formatter):
    """Formats log records as single-line JSON with secret redaction."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_secrets(record.getMessage()),
        }
        for extra_key in ("request_id", "method", "path", "status", "latency_ms", "actor", "channel", "thread_id"):
            val = getattr(record, extra_key, None)
            if val is not None:
                payload[extra_key] = val
        if record.exc_info:
            payload["exception"] = redact_secrets(self.formatException(record.exc_info))
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(log_format: str = "text", level: int = logging.INFO) -> logging.Logger:
    """Configure root 'maintidoc' logger for either human-readable text or structured JSON."""
    logger = logging.getLogger("maintidoc")
    logger.setLevel(level)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        logger.addHandler(handler)
    formatter: logging.Formatter = (
        JsonFormatter()
        if log_format.strip().lower() == "json"
        else logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )
    for handler in logger.handlers:
        handler.setFormatter(formatter)
    logger.propagate = False
    return logger
