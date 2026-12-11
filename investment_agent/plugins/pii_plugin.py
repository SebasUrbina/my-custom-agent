"""PII redaction of user input, implemented as an ADK plugin.

Runs in `on_user_message_callback` as the *first* plugin (before the
prompt-injection guard): RUT, e-mail, phone and payment-card numbers typed by
the customer are replaced by placeholders *before* the message is screened by
the guard classifier, stored in the session or sent to any model.
The advisor never needs those identifiers: the customer is already bound to
the session through the authenticated `user_id`.

The message is redacted in place and the callback returns ``None`` so the
next plugin (the guard) still runs on the redacted text: ADK stops calling
plugins as soon as one returns a value.
"""

from __future__ import annotations

import json
import logging

from google.adk.plugins.base_plugin import BasePlugin
from opentelemetry import trace

from .. import config
from ..privacy import redact_user_input

logger = logging.getLogger("investment_agent.privacy")


class PiiRedactionPlugin(BasePlugin):
    def __init__(
        self,
        root_agent_name: str | None = None,
        enabled: bool | None = None,
        name: str = "pii_redaction",
    ):
        super().__init__(name)
        self._root_agent_name = root_agent_name
        self._enabled = config.PII_REDACT_USER_INPUT if enabled is None else enabled

    async def on_user_message_callback(self, *, invocation_context, user_message):
        if not self._enabled or not user_message or not user_message.parts:
            return None
        if self._root_agent_name and invocation_context.agent.name != self._root_agent_name:
            return None

        found: list[str] = []
        for part in user_message.parts:
            if getattr(part, "text", None):
                redacted, categories = redact_user_input(part.text)
                if categories:
                    found.extend(categories)
                    part.text = redacted  # in place: keeps the plugin chain going

        if not found:
            return None
        categories = sorted(set(found))
        trace.get_current_span().set_attribute("app.pii_redacted", ",".join(categories))
        logger.info(
            json.dumps(
                {
                    "event": "pii_redacted_from_user_input",
                    "invocation_id": invocation_context.invocation_id,
                    "session_id": invocation_context.session.id,
                    "categories": categories,
                }
            )
        )
        return None
