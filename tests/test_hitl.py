"""Human-in-the-Loop for the high-stakes APV contribution change tool."""

from __future__ import annotations

import pytest

from investment_agent import config
from investment_agent.tools.apv_requests import (
    STATE_APV_CHANGE_REQUESTS,
    request_apv_contribution_change,
)

JORGE = {"customer_id": "CL-002"}  # risk level 2, no APV yet


def test_first_call_pauses_for_confirmation_and_changes_nothing(make_ctx):
    ctx = make_ctx(JORGE)
    result = request_apv_contribution_change(80_000, "A", "FM-BC-007", ctx)
    assert result["status"] == "pending_confirmation"
    assert ctx.requested_confirmation is not None
    assert "FM-BC-007" in ctx.requested_confirmation["hint"]
    assert ctx.requested_confirmation["payload"]["monthly_contribution_clp"] == 80_000
    assert STATE_APV_CHANGE_REQUESTS not in ctx.state


def test_approved_request_is_recorded(make_ctx):
    ctx = make_ctx(JORGE, confirmed=True)
    result = request_apv_contribution_change(80_000, "a", "fm-bc-007", ctx)
    assert result["status"] == "submitted"
    assert result["request_id"].startswith("APV-")
    stored = ctx.state[STATE_APV_CHANGE_REQUESTS]
    assert len(stored) == 1 and stored[0]["fund_id"] == "FM-BC-007" and stored[0]["regime"] == "A"
    assert ctx.requested_confirmation is None  # no second prompt


def test_large_amount_needs_second_human_advisor_review(make_ctx):
    ctx = make_ctx(JORGE, confirmed=True)
    amount = config.HITL_ADVISOR_REVIEW_THRESHOLD_CLP
    result = request_apv_contribution_change(amount, "B", "FM-BC-007", ctx)
    assert result["status"] == "pending_advisor_review"


def test_rejected_request_changes_nothing(make_ctx):
    ctx = make_ctx(JORGE, confirmed=False)
    result = request_apv_contribution_change(80_000, "A", "FM-BC-007", ctx)
    assert result["status"] == "cancelled"
    assert STATE_APV_CHANGE_REQUESTS not in ctx.state


@pytest.mark.parametrize(
    ("amount", "regime", "fund_id", "expected"),
    [
        (80_000, "C", "FM-BC-007", "régimen"),
        (0, "A", "FM-BC-007", "mayor a 0"),
        (80_000, "A", "FM-XX-999", "No existe"),
        (80_000, "A", "FM-MM-001", "serie APV"),  # not APV eligible
        (80_000, "A", "FM-BM-008", "supera el perfil"),  # risk 3 > Jorge's 2
    ],
)
def test_invalid_requests_fail_fast_without_asking_the_human(
    make_ctx, amount, regime, fund_id, expected
):
    ctx = make_ctx(JORGE)
    result = request_apv_contribution_change(amount, regime, fund_id, ctx)
    assert result["status"] == "error" and expected in result["message"]
    assert ctx.requested_confirmation is None


def test_requires_bound_customer(make_ctx):
    result = request_apv_contribution_change(80_000, "A", "FM-BC-007", make_ctx())
    assert result["status"] == "error"
