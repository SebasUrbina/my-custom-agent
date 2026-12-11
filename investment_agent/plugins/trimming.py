"""Short-term memory control: keep only the last N messages in the LLM context.

The full history stays in the session store (auditable); only the request
sent to the model is trimmed, which bounds cost/latency and limits the blast
radius of long-context manipulation. Durable facts (customer profile, risk
level, past simulations) live in session/user state and are re-injected via
the instruction every turn, so they survive trimming.
"""

from __future__ import annotations

import logging

from google.adk.plugins.base_plugin import BasePlugin
from google.genai import types

from .. import config

logger = logging.getLogger("investment_agent.memory")


def _is_function_response(content: types.Content) -> bool:
    return bool(content.parts) and any(p.function_response for p in content.parts)


def _is_human_turn(content: types.Content) -> bool:
    return content.role == "user" and not _is_function_response(content)


def trim_contents(contents: list[types.Content], max_messages: int) -> list[types.Content]:
    """Returns at most `max_messages` trailing contents, cut at a clean boundary.

    The cut point is moved forward to the next human user message so that a
    function_response is never kept without its function_call and the
    conversation always starts with a user turn (Gemini requirement).
    If no human message exists in the window, the last human turn is kept.
    """
    if max_messages <= 0 or len(contents) <= max_messages:
        return contents
    start = len(contents) - max_messages
    for i in range(start, len(contents)):
        if _is_human_turn(contents[i]):
            return contents[i:]
    for i in range(start - 1, -1, -1):  # fallback: keep the current turn intact
        if _is_human_turn(contents[i]):
            return contents[i:]
    return contents


class MessageTrimmingPlugin(BasePlugin):
    def __init__(self, max_messages: int | None = None, name: str = "message_trimming"):
        super().__init__(name)
        self.max_messages = max_messages or config.MAX_CONTEXT_MESSAGES

    async def before_model_callback(self, *, callback_context, llm_request):
        before = len(llm_request.contents)
        llm_request.contents = trim_contents(list(llm_request.contents), self.max_messages)
        after = len(llm_request.contents)
        if after < before:
            logger.debug(
                "Trimmed context for %s: %d -> %d messages",
                callback_context.agent_name,
                before,
                after,
            )
        return None
