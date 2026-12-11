"""Observability plugin: structured logs + OpenTelemetry span enrichment.

ADK already emits OpenTelemetry spans for every invocation, agent run, LLM
call and tool call (visible in the `adk web` Trace tab, or in Cloud Trace with
`--otel_to_cloud`). This plugin adds the business/ops layer on top:

* one JSON log line per LLM call (agent, model, latency, token usage)
* **intent logging before execution**:
  - ``llm_planned_actions``: the tool calls the model decided to make, logged
    as soon as the model answers and *before* ADK dispatches them
  - ``tool_intent``: logged in ``before_tool_callback`` right before each tool
    runs, with PII-scrubbed arguments and a ``high_stakes`` flag
* one JSON log line per tool outcome (tool, latency, status)
* one JSON summary per turn (total latency, #LLM calls, #tool calls, tokens)
* custom attributes on the active span (customer risk level, tool status...)

Every argument, preview and error string goes through ``privacy.scrub``
(active PII scrubbing) before it is logged or attached to a span; the JSON
formatter scrubs the final line again as defence in depth.

JSON lines are parsed natively by Cloud Logging on Cloud Run.
"""

from __future__ import annotations

import json
import logging
import time
from collections import defaultdict
from dataclasses import dataclass, field

from google.adk.plugins.base_plugin import BasePlugin
from opentelemetry import trace

from .. import config
from ..privacy import scrub, scrub_text

logger = logging.getLogger("investment_agent.observability")

# Tools that change customer data / money and therefore go through HITL.
HIGH_STAKES_TOOLS = frozenset({"request_apv_contribution_change"})
_MAX_ARG_CHARS = 300


@dataclass
class _TurnStats:
    started: float = field(default_factory=time.perf_counter)
    llm_calls: int = 0
    tool_calls: int = 0
    tool_errors: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0
    agents: set[str] = field(default_factory=set)
    tools: list[str] = field(default_factory=list)


def _log(payload: dict, level: int = logging.INFO) -> None:
    logger.log(level, json.dumps(payload, ensure_ascii=False, default=str))


def _safe_args(args: dict | None) -> dict:
    """PII-scrubbed, size-bounded copy of tool arguments for logs/spans."""
    safe = scrub(dict(args or {}))
    return {
        k: (v[:_MAX_ARG_CHARS] + "..." if isinstance(v, str) and len(v) > _MAX_ARG_CHARS else v)
        for k, v in safe.items()
    }


class ObservabilityPlugin(BasePlugin):
    def __init__(self, name: str = "observability"):
        super().__init__(name)
        self._turns: dict[str, _TurnStats] = defaultdict(_TurnStats)
        self._model_starts: dict[tuple[str, str], float] = {}
        self._tool_starts: dict[str, float] = {}

    # -- turn ---------------------------------------------------------------
    async def before_run_callback(self, *, invocation_context):
        self._turns[invocation_context.invocation_id] = _TurnStats()
        span = trace.get_current_span()
        state = invocation_context.session.state
        span.set_attribute("app.customer_id", str(state.get("customer_id", "unbound")))
        span.set_attribute("app.risk_level", str(state.get("risk_level", "unknown")))
        return None

    async def after_run_callback(self, *, invocation_context):
        stats = self._turns.pop(invocation_context.invocation_id, None)
        if stats is None:
            return None
        _log(
            {
                "event": "turn_completed",
                "invocation_id": invocation_context.invocation_id,
                "session_id": invocation_context.session.id,
                "user_id": invocation_context.user_id,
                # Root turn vs. nested specialist run (AgentTool inherits plugins).
                "runner_agent": invocation_context.agent.name,
                "latency_ms": round((time.perf_counter() - stats.started) * 1000),
                "llm_calls": stats.llm_calls,
                "tool_calls": stats.tool_calls,
                "tool_errors": stats.tool_errors,
                "tools": stats.tools,
                "agents": sorted(stats.agents),
                "prompt_tokens": stats.prompt_tokens,
                "output_tokens": stats.output_tokens,
            }
        )
        return None

    # -- model --------------------------------------------------------------
    async def before_model_callback(self, *, callback_context, llm_request):
        key = (callback_context.invocation_id, callback_context.agent_name)
        self._model_starts[key] = time.perf_counter()
        stats = self._turns[callback_context.invocation_id]
        stats.llm_calls += 1
        stats.agents.add(callback_context.agent_name)
        return None

    async def after_model_callback(self, *, callback_context, llm_response):
        if llm_response.partial:
            return None
        key = (callback_context.invocation_id, callback_context.agent_name)
        start = self._model_starts.pop(key, None)
        usage = llm_response.usage_metadata
        prompt_tokens = (usage.prompt_token_count or 0) if usage else 0
        output_tokens = (usage.candidates_token_count or 0) if usage else 0
        stats = self._turns[callback_context.invocation_id]
        stats.prompt_tokens += prompt_tokens
        stats.output_tokens += output_tokens

        payload = {
            "event": "llm_call",
            "invocation_id": callback_context.invocation_id,
            "agent": callback_context.agent_name,
            "model": llm_response.model_version,
            "latency_ms": round((time.perf_counter() - start) * 1000) if start else None,
            "prompt_tokens": prompt_tokens,
            "output_tokens": output_tokens,
            "finish_reason": str(llm_response.finish_reason)
            if llm_response.finish_reason
            else None,
        }
        if config.LOG_CONTENT_PREVIEW and llm_response.content and llm_response.content.parts:
            text = " ".join(p.text for p in llm_response.content.parts if p.text)
            payload["response_preview"] = scrub_text(text[:200])
        _log(payload)

        # Intent logging: what the model decided to do, before ADK executes it.
        planned = [
            {
                "tool": p.function_call.name,
                "call_id": p.function_call.id,
                "args": _safe_args(p.function_call.args),
                "high_stakes": p.function_call.name in HIGH_STAKES_TOOLS,
            }
            for p in (llm_response.content.parts if llm_response.content else None) or []
            if p.function_call
        ]
        if planned:
            _log(
                {
                    "event": "llm_planned_actions",
                    "invocation_id": callback_context.invocation_id,
                    "agent": callback_context.agent_name,
                    "actions": planned,
                }
            )
        return None

    async def on_model_error_callback(self, *, callback_context, llm_request, error):
        _log(
            {
                "event": "llm_error",
                "invocation_id": callback_context.invocation_id,
                "agent": callback_context.agent_name,
                "error": scrub_text(repr(error)),
            },
            logging.ERROR,
        )
        return None

    # -- tools --------------------------------------------------------------
    async def before_tool_callback(self, *, tool, tool_args, tool_context):
        self._tool_starts[tool_context.function_call_id or tool.name] = time.perf_counter()
        high_stakes = tool.name in HIGH_STAKES_TOOLS
        span = trace.get_current_span()
        span.set_attribute("app.tool.intent", tool.name)
        span.set_attribute("app.tool.high_stakes", high_stakes)
        # Logged BEFORE execution so the audit trail shows what was attempted
        # even if the tool crashes, hangs or is stopped by a HITL rejection.
        _log(
            {
                "event": "tool_intent",
                "invocation_id": tool_context.invocation_id,
                "agent": tool_context.agent_name,
                "tool": tool.name,
                "call_id": tool_context.function_call_id,
                "args": _safe_args(tool_args),
                "high_stakes": high_stakes,
            },
            logging.WARNING if high_stakes else logging.INFO,
        )
        return None

    async def after_tool_callback(self, *, tool, tool_args, tool_context, result):
        start = self._tool_starts.pop(tool_context.function_call_id or tool.name, None)
        status = result.get("status", "success") if isinstance(result, dict) else "success"
        stats = self._turns[tool_context.invocation_id]
        stats.tool_calls += 1
        stats.tools.append(tool.name)
        if status == "error":
            stats.tool_errors += 1
        span = trace.get_current_span()
        span.set_attribute("app.tool.status", status)
        _log(
            {
                "event": "tool_call",
                "invocation_id": tool_context.invocation_id,
                "agent": tool_context.agent_name,
                "tool": tool.name,
                "call_id": tool_context.function_call_id,
                "arg_names": sorted(tool_args),
                "status": status,
                "latency_ms": round((time.perf_counter() - start) * 1000) if start else None,
            }
        )
        return None

    async def on_tool_error_callback(self, *, tool, tool_args, tool_context, error):
        self._tool_starts.pop(tool_context.function_call_id or tool.name, None)
        _log(
            {
                "event": "tool_exception",
                "invocation_id": tool_context.invocation_id,
                "tool": tool.name,
                "error": scrub_text(repr(error)),
            },
            logging.ERROR,
        )
        return None
