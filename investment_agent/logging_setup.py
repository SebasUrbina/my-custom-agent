"""Structured (JSON) logging configuration with active PII scrubbing, idempotent."""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime

from . import config
from .privacy import scrub

_CONFIGURED = False


class JsonFormatter(logging.Formatter):
    """Emits one JSON object per line; Cloud Logging maps `severity` natively.

    Every payload (and exception text) goes through `privacy.scrub` before it
    is written, so PII never reaches stdout / Cloud Logging even if a caller
    forgets to minimise what it logs.
    """

    def __init__(self, scrub_pii: bool | None = None):
        super().__init__()
        self.scrub_pii = config.PII_SCRUBBING_ENABLED if scrub_pii is None else scrub_pii

    def format(self, record: logging.LogRecord) -> str:
        message = record.getMessage()
        try:
            payload = json.loads(message)
            if not isinstance(payload, dict):
                payload = {"message": message}
        except (json.JSONDecodeError, TypeError):
            payload = {"message": message}
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        if self.scrub_pii:
            payload = scrub(payload)
        payload.update(
            {
                "severity": record.levelname,
                "logger": record.name,
                "timestamp": datetime.now(UTC).isoformat(),
            }
        )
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
