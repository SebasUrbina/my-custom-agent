"""Shared fixtures: a minimal ToolContext stand-in and offline config."""

from __future__ import annotations

import os

import pytest
from dotenv import load_dotenv

load_dotenv()
# Unit tests never call real models: the semantic guard is off unless a test
# opts in explicitly (the integration eval flips it back on).
os.environ["GUARD_LLM_ENABLED"] = "false"
os.environ.setdefault("GOOGLE_API_KEY", "test-key")


class FakeToolContext:
    """Duck-typed ToolContext: tools only use `.state`."""

    def __init__(self, state: dict | None = None):
        self.state = dict(state or {})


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
