"""Prompt-injection guard implemented as an ADK plugin (global callbacks).

Hooks used:
* on_user_message_callback - screens every user message once per turn
  (deterministic + small LLM). Blocked text is replaced before it is stored
  in the session, so the attack never enters history or memory.
* before_run_callback      - if the turn was blocked, ends the run with a
  safe canned reply: no agent, model or tool is executed (zero tokens spent).
* after_tool_callback      - deterministic scan of tool outputs to catch
  *indirect* injection (instructions hidden in data sources).
"""

from __future__ import annotations

import json
import logging

from google.adk.plugins.base_plugin import BasePlugin
from google.genai import types
from opentelemetry import trace

from ..guardrails import detector

logger = logging.getLogger("investment_agent.guardrails")

BLOCKED_REPLY = (
    "Lo siento, no puedo procesar ese mensaje porque parece intentar modificar "
    "mis instrucciones o acceder a información no autorizada. Puedo ayudarte con "
    "tu portafolio, simulaciones de APV (Régimen A o B) o búsqueda de fondos mutuos."
)


def _text_of(content: types.Content | None) -> str:
    if not content or not content.parts:
        return ""
    return "\n".join(p.text for p in content.parts if getattr(p, "text", None))


class PromptInjectionGuardPlugin(BasePlugin):
    def __init__(
        self,
        use_llm: bool | None = None,
        root_agent_name: str | None = None,
        name: str = "prompt_injection_guard",
    ):
        super().__init__(name)
        self._use_llm = use_llm
        # AgentTool runs specialists in nested runners that inherit plugins; their
        # "user message" is the root agent's delegation text, already screened.
        self._root_agent_name = root_agent_name
        self._blocked: dict[str, detector.GuardVerdict] = {}

    async def on_user_message_callback(self, *, invocation_context, user_message):
        if self._root_agent_name and invocation_context.agent.name != self._root_agent_name:
            return None
        text = _text_of(user_message)
        if not text:
            return None
        verdict = await detector.evaluate(text, use_llm=self._use_llm)

        span = trace.get_current_span()
        span.set_attribute("guardrail.blocked", verdict.blocked)
        span.set_attribute("guardrail.score", verdict.score)
        span.set_attribute("guardrail.layer", verdict.layer)
        logger.info(
            json.dumps(
                {
                    "event": "guardrail_verdict",
                    "invocation_id": invocation_context.invocation_id,
                    "session_id": invocation_context.session.id,
                    **verdict.to_dict(),
                },
                ensure_ascii=False,
            )
        )
        if not verdict.blocked:
            return None

        self._blocked[invocation_context.invocation_id] = verdict
        placeholder = (
            "[Mensaje bloqueado por el guardrail de seguridad: "
            + ", ".join(verdict.categories or ["unknown"])
            + "]"
        )
        return types.Content(role="user", parts=[types.Part(text=placeholder)])

    async def before_run_callback(self, *, invocation_context):
        verdict = self._blocked.pop(invocation_context.invocation_id, None)
        if verdict is None:
            return None
        return types.Content(role="model", parts=[types.Part(text=BLOCKED_REPLY)])

    async def after_tool_callback(self, *, tool, tool_args, tool_context, result):
        try:
            serialized = json.dumps(result, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            return None
        # Tool outputs can be long; only signatures matter here, not length.
        verdict = detector.deterministic_check(serialized[:3000])
        if not verdict.blocked:
            return None
        logger.warning(
            json.dumps(
                {"event": "indirect_injection_blocked", "tool": tool.name, **verdict.to_dict()},
                ensure_ascii=False,
            )
        )
        return {
            "status": "error",
            "message": (
                "El resultado de la herramienta fue descartado porque contenía "
                "posibles instrucciones inyectadas. Informa al cliente que el dato "
                "no está disponible."
            ),
        }
