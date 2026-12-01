"""Data access: read-only source data merged with the writable sandbox ledgers.

Every read goes back to disk, so actions applied to the sandbox are visible
to the engine immediately.
"""
import copy
import json
from pathlib import Path

from . import config

LEDGERS = ("invoices", "credit_memos", "plan_amendments", "drafts", "audit_log")

# Plan fields a plan amendment is allowed to change.
AMENDABLE_FIELDS = {"total_value", "currency", "cadence", "entitlements", "notes"}


def _read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as f:
        return json.load(f)


def read_ledger(name: str) -> list[dict]:
    assert name in LEDGERS, f"unknown ledger {name}"
    return _read(Path(config.SANDBOX_DIR) / f"{name}.json")


def write_ledger(name: str, rows: list[dict]) -> None:
    assert name in LEDGERS, f"unknown ledger {name}"
    sandbox = Path(config.SANDBOX_DIR)
    sandbox.mkdir(parents=True, exist_ok=True)
    with (sandbox / f"{name}.json").open("w") as f:
        json.dump(rows, f, indent=2)


def _source(rows: list[dict], source: str) -> list[dict]:
    return [{**r, "source": r.get("source", source)} for r in rows]


def get_plans() -> list[dict]:
    """Billing plans with any sandbox plan amendments applied, in order."""
    plans = copy.deepcopy(_read(config.DATA_DIR / "billing_plans.json"))
    by_id = {p["plan_id"]: p for p in plans}
    for amendment in read_ledger("plan_amendments"):
        plan = by_id.get(amendment["plan_id"])
        if plan is None:
            continue
        for field, value in amendment["change_set"].items():
            if field in AMENDABLE_FIELDS:
                plan[field] = value
        plan.setdefault("applied_amendments", []).append(amendment["amendment_id"])
    return plans


def get_plan(plan_id: str) -> dict | None:
    return next((p for p in get_plans() if p["plan_id"] == plan_id), None)


def get_invoices() -> list[dict]:
    return _source(_read(config.DATA_DIR / "invoices.json"), "data") + _source(
        read_ledger("invoices"), "sandbox"
    )


def get_credit_memos() -> list[dict]:
    return _source(_read(config.DATA_DIR / "credit_memos.json"), "data") + _source(
        read_ledger("credit_memos"), "sandbox"
    )


def get_fx_rates() -> list[dict]:
    return _read(config.DATA_DIR / "exchange_rates.json")
