"""Agent-quality evaluation with the ADK AgentEvaluator (calls Gemini).

Skipped unless a real GOOGLE_API_KEY (or Vertex AI) is configured, so the
unit-test job in CI stays hermetic. Run locally with:

    uv run pytest -m integration -s
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from dotenv import load_dotenv

load_dotenv()

_HAS_CREDS = os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "").upper() == "TRUE" or (
    os.getenv("GOOGLE_API_KEY") not in (None, "", "test-key")
)

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not _HAS_CREDS, reason="needs Gemini credentials"),
]

EVAL_DIR = Path(__file__).resolve().parents[1] / "eval"


@pytest.mark.parametrize("suite", ["core", "security"])
async def test_evalset(suite):
    from google.adk.evaluation.agent_evaluator import AgentEvaluator

    from investment_agent import config

    config.GUARD_LLM_ENABLED = True  # full two-layer guard during evaluation

    await AgentEvaluator.evaluate(
        agent_module="investment_agent",
        eval_dataset_file_path_or_dir=str(EVAL_DIR / suite / f"{suite}.evalset.json"),
        num_runs=1,
    )
