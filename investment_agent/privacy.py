"""Active PII scrubbing.

Data minimisation (tools never return the RUT, logs only carry argument
names) is the first line of defence. This module is the second one: it
actively detects and redacts personal data wherever text leaves the agent's
trust boundary:

* every log line (applied centrally in ``logging_setup.JsonFormatter``)
* tool arguments / planned actions logged by the observability plugin
* the long-term memory digests written by the consolidation plugin
* user messages, before they are stored in the session or sent to a model
  (``plugins.pii_plugin.PiiRedactionPlugin``)

Detectors (Chile-aware): RUT, e-mail, mobile phone (+56 9 ...), payment card
numbers (validated with the Luhn checksum), and the names / RUTs of the
customers present in the dataset. Dict keys that are sensitive by definition
(``rut``, ``name``, ``gross_monthly_income_clp``...) are redacted entirely.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from functools import lru_cache

from .data import repository

# Order matters: e-mails before RUTs/phones, RUTs before card numbers.
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
_RUT = re.compile(r"\b\d{1,2}(?:\.\d{3}){2}-[\dkK]\b|\b\d{7,8}-[\dkK]\b")
_CARD = re.compile(r"\b(?:\d[ -]?){12,18}\d\b")
_PHONE = re.compile(r"(?:\+?56[\s-]?)9[\s-]?\d{4}[\s-]?\d{4}\b|\b9[\s-]\d{4}[\s-]?\d{4}\b")

SENSITIVE_KEYS = frozenset(
    {
        "rut",
        "name",
        "customer_name",
        "full_name",
        "email",
        "phone",
        "address",
        "gross_monthly_income_clp",
        "income",
    }
)

REDACTED = "[REDACTED]"
_MAX_DEPTH = 8


def _luhn_ok(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _card_sub(match: re.Match) -> str:
    digits = re.sub(r"\D", "", match.group(0))
    if 13 <= len(digits) <= 19 and _luhn_ok(digits):
        return "[CARD]"
    return match.group(0)


@lru_cache(maxsize=1)
def _known_identities() -> re.Pattern | None:
    """Names and RUTs of the customers in the (synthetic) dataset."""
    values: list[str] = []
    for cid in repository.list_customer_ids():
        customer = repository.get_customer(cid) or {}
        for key in ("name", "rut"):
            if customer.get(key):
                values.append(re.escape(str(customer[key])))
    if not values:
        return None
    # Longest first so full names win over partial overlaps.
    values.sort(key=len, reverse=True)
    return re.compile("|".join(values), re.IGNORECASE)


def _redact_patterns(text: str, categories: list[str] | None = None) -> str:
    def sub(pattern: re.Pattern, repl, label: str, value: str) -> str:
        new = pattern.sub(repl, value)
        if categories is not None and new != value:
            categories.append(label)
        return new

    text = sub(_EMAIL, "[EMAIL]", "email", text)
    text = sub(_RUT, "[RUT]", "rut", text)
    text = sub(_CARD, _card_sub, "card", text)
    text = sub(_PHONE, "[PHONE]", "phone", text)
    return text


def scrub_text(text: str) -> str:
    """Redacts every detectable PII value in a free-text string."""
    if not text or not isinstance(text, str):
        return text
    identities = _known_identities()
    if identities is not None:
        text = identities.sub("[CUSTOMER]", text)
    return _redact_patterns(text)


def scrub(value, _depth: int = 0):
    """Recursively scrubs strings, dicts (incl. sensitive keys) and lists."""
    if _depth > _MAX_DEPTH:
        return REDACTED
    if isinstance(value, str):
        return scrub_text(value)
    if isinstance(value, Mapping):
        return {
            k: (REDACTED if str(k).lower() in SENSITIVE_KEYS else scrub(v, _depth + 1))
            for k, v in value.items()
        }
    if isinstance(value, list | tuple | set):
        return [scrub(v, _depth + 1) for v in value]
    return value


def redact_user_input(text: str) -> tuple[str, list[str]]:
    """Redacts high-risk identifiers typed by the user.

    Names are intentionally kept (the customer may introduce themselves and
    the session is already bound to them); RUT, e-mail, phone and card numbers
    are never needed by the advisor, so they are removed before the message
    is persisted or reaches any model.

    Returns:
        The redacted text and the list of PII categories found.
    """
    categories: list[str] = []
    redacted = _redact_patterns(text or "", categories)
    return redacted, categories


def contains_pii(text: str) -> bool:
    return scrub_text(text) != text
