"""Structured (JSON) logging configuration, idempotent."""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime

from . import config

_CONFIGURED = False


class JsonFormatter(logging.Formatter):
    """Emits one JSON object per line; Cloud Logging maps `severity` natively."""

    def format(self, record: logging.LogRecord) -> str:
        message = record.getMessage()
        try:
            payload = json.loads(message)
            if not isinstance(payload, dict):
                payload = {"message": message}
        except (json.JSONDecodeError, TypeError):
            payload = {"message": message}
        payload.update(
            {
                "severity": record.levelname,
                "logger": record.name,
                "timestamp": datetime.now(UTC).isoformat(),
            }
        )
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def setup_logging() -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    app_logger = logging.getLogger("investment_agent")
    app_logger.setLevel(config.LOG_LEVEL)
    app_logger.addHandler(handler)
    app_logger.propagate = False
    _CONFIGURED = True
