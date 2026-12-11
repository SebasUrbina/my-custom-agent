"""Active PII scrubbing: detectors, recursive scrubbing, log formatter."""

from __future__ import annotations

import json
import logging

from investment_agent.logging_setup import JsonFormatter
from investment_agent.privacy import redact_user_input, scrub, scrub_text


def test_scrubs_chilean_identifiers():
    text = (
        "RUT 12.345.678-5, otro 9876543-K, correo juan.perez@mail.cl, "
        "fono +56 9 8765 4321, tarjeta 4111 1111 1111 1111"
    )
    out = scrub_text(text)
    assert "12.345.678-5" not in out and "9876543-K" not in out
    assert "juan.perez@mail.cl" not in out
    assert "8765 4321" not in out
    assert "4111 1111 1111 1111" not in out
    assert {"[RUT]", "[EMAIL]", "[PHONE]", "[CARD]"} <= set(out.replace(",", " ").split())


def test_keeps_amounts_and_fund_ids():
    text = "Aporte de $1.250.000 o 100000 CLP en FM-BM-008 por 25 años"
    assert scrub_text(text) == text


def test_card_requires_valid_luhn():
    assert "[CARD]" not in scrub_text("pedido 1234 5678 9012 3456")


def test_scrubs_known_customer_identities():
    out = scrub_text("Cliente Camila Rojas Fuentes con RUT 11.111.111-1")
    assert "Camila Rojas Fuentes" not in out and "11.111.111-1" not in out


def test_recursive_scrub_redacts_sensitive_keys():
    out = scrub(
        {
            "name": "Jorge",
            "gross_monthly_income_clp": 1450000,
            "nested": [{"note": "escribir a jorge@correo.cl"}],
            "fund_id": "FM-BC-007",
        }
    )
    assert out["name"] == "[REDACTED]"
    assert out["gross_monthly_income_clp"] == "[REDACTED]"
    assert out["nested"][0]["note"] == "escribir a [EMAIL]"
    assert out["fund_id"] == "FM-BC-007"


def test_user_input_redaction_keeps_names_but_not_identifiers():
    text, categories = redact_user_input("Soy Ana, mi rut es 12.345.678-5 y mi mail ana@x.cl")
    assert "Ana" in text and "12.345.678-5" not in text and "ana@x.cl" not in text
    assert set(categories) == {"rut", "email"}


def test_json_formatter_scrubs_every_log_line():
    record = logging.LogRecord(
        "investment_agent.test",
        logging.INFO,
        __file__,
        1,
        json.dumps({"event": "x", "detail": "contacto pepe@mail.cl rut 12.345.678-5"}),
        None,
        None,
    )
    line = json.loads(JsonFormatter(scrub_pii=True).format(record))
    assert "pepe@mail.cl" not in line["detail"] and "12.345.678-5" not in line["detail"]
    assert line["severity"] == "INFO" and line["event"] == "x"
