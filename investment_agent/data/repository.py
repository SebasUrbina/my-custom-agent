"""Read-only access layer over the synthetic JSON datasets.

Kept separate from the tools so it can be swapped for a real core-banking
API or database without touching the agent.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

_DATA_DIR = Path(__file__).parent


@lru_cache(maxsize=1)
def _customers() -> dict[str, dict]:
    raw = json.loads((_DATA_DIR / "customers.json").read_text(encoding="utf-8"))
    return {c["customer_id"]: c for c in raw["customers"]}


@lru_cache(maxsize=1)
def _funds() -> dict[str, dict]:
    raw = json.loads((_DATA_DIR / "funds.json").read_text(encoding="utf-8"))
    return {f["fund_id"]: f for f in raw["funds"]}


def get_customer(customer_id: str) -> dict | None:
    return _customers().get(customer_id.strip().upper()) if customer_id else None


def list_customer_ids() -> list[str]:
    return sorted(_customers())


def get_fund(fund_id: str) -> dict | None:
    return _funds().get(fund_id.strip().upper()) if fund_id else None


def list_funds() -> list[dict]:
    return list(_funds().values())
