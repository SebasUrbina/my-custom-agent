"""Central configuration, driven by environment variables.

Every value has a safe default so the agent runs locally with only a
`GOOGLE_API_KEY` (AI Studio) or Vertex AI credentials.
"""

from __future__ import annotations

import os


def _bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


# --- Models -----------------------------------------------------------------
# Main reasoning model for the advisor and its specialists.
AGENT_MODEL: str = os.getenv("AGENT_MODEL", "gemini-3.8-flash")
# Small/cheap model used by the semantic prompt-injection classifier.
GUARD_MODEL: str = os.getenv("GUARD_MODEL", "gemini-3.5-flash-lite")

# --- Context & memory -------------------------------------------------------
# Number of most recent conversation messages (Content entries) sent to the LLM.
MAX_CONTEXT_MESSAGES: int = _int("MAX_CONTEXT_MESSAGES", 15)
# Customer used when the ADK user_id does not match a synthetic customer
# (e.g. the default "user" in `adk web`).
DEFAULT_CUSTOMER_ID: str = os.getenv("DEFAULT_CUSTOMER_ID", "CL-001")
# How many past APV simulations are remembered per user (user: scoped state).
MAX_REMEMBERED_SIMULATIONS: int = _int("MAX_REMEMBERED_SIMULATIONS", 5)

# --- Guardrails -------------------------------------------------------------
# Enable the semantic (LLM) layer of the prompt-injection guard.
GUARD_LLM_ENABLED: bool = _bool("GUARD_LLM_ENABLED", True)
# Confidence above which the LLM classifier verdict blocks the message.
GUARD_LLM_THRESHOLD: float = float(os.getenv("GUARD_LLM_THRESHOLD", "0.7"))
# Hard limit on user message length (characters).
GUARD_MAX_INPUT_CHARS: int = _int("GUARD_MAX_INPUT_CHARS", 4000)

# --- Observability ----------------------------------------------------------
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
# Log prompts/responses previews in structured logs (disable in prod for PII).
LOG_CONTENT_PREVIEW: bool = _bool("LOG_CONTENT_PREVIEW", False)
