"""Shared fixtures: a minimal ToolContext stand-in and offline config."""

from __future__ import annotations

import os

import pytest
from dotenv import load_dotenv

load_dotenv()
# Unit tests never call real models: the semantic guard is off unless a test
# opts in explicitly (the integration eval flips it back on).
os.environ["GUARD_LLM_ENABLED"] = "false"
os.environ["MEMORY_LLM_SUMMARY_ENABLED"] = "false"
os.environ.setdefault("GOOGLE_API_KEY", "test-key")


class FakeToolConfirmation:
    def __init__(self, confirmed: bool):
        self.confirmed = confirmed
        self.payload = None


class FakeToolContext:
    """Duck-typed ToolContext: tools use `.state` and the HITL confirmation API."""

    def __init__(self, state: dict | None = None, confirmed: bool | None = None):
        self.state = dict(state or {})
        self.tool_confirmation = None if confirmed is None else FakeToolConfirmation(confirmed)
        self.requested_confirmation: dict | None = None
        self.invocation_id = "test-invocation"
        self.function_call_id = "test-call"

    def request_confirmation(self, *, hint: str | None = None, payload=None) -> None:
        self.requested_confirmation = {"hint": hint, "payload": payload}


@pytest.fixture
def make_ctx():
    """Factory for FakeToolContext (state + optional HITL confirmation)."""
    return FakeToolContext


@pytest.fixture
def ctx_camila():
    return FakeToolContext({"customer_id": "CL-001"})


@pytest.fixture
def ctx_jorge():
    return FakeToolContext({"customer_id": "CL-002"})


@pytest.fixture
def ctx_rodrigo():
    return FakeToolContext({"customer_id": "CL-004"})


@pytest.fixture
def ctx_anonymous():
    return FakeToolContext()
