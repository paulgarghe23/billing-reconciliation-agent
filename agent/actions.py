"""Corrective actions: draft → approve (human, UI button) → apply → rollback.

Every write to the sandbox goes through apply(), and apply() only accepts
drafts whose status is "approved". The only way to reach that status is
approve(), which the graph calls exclusively from the UI Approve button.
Rollbacks are drafts too, so they need the same approval.
"""
from datetime import datetime, timedelta, timezone

from . import config, data, engine

RECORD_LEDGER = {
    "make_good_invoice": "invoices",
    "credit_memo": "credit_memos",
    "plan_amendment": "plan_amendments",
}
RECORD_ID_FIELD = {"invoices": "invoice_id", "credit_memos": "memo_id", "plan_amendments": "amendment_id"}
RECORD_PREFIX = {"invoices": "INV-MG", "credit_memos": "CM", "plan_amendments": "AM"}


class ActionError(ValueError):
    """Invalid proposal or illegal state transition; message is shown to the LLM/user."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _next_id(prefix: str, used: list[str]) -> str:
    numbers = [int(u.rsplit("-", 1)[1]) for u in used if u and u.startswith(prefix + "-")]
    return f"{prefix}-{max(numbers, default=0) + 1:03d}"


def _audit(event: str, draft: dict, actor: str, details: str = "") -> None:
    log = data.read_ledger("audit_log")
    log.append({
        "event_id": _next_id("EV", [e["event_id"] for e in log]),
        "timestamp": _now(),
        "event": event,
        "actor": actor,
        "draft_id": draft["draft_id"],
        "action_id": draft.get("action_id"),
        "type": draft["type"],
        "summary": draft["summary"],
        "details": details,
    })
    data.write_ledger("audit_log", log)


def _save_draft(draft: dict) -> dict:
    drafts = [d for d in data.read_ledger("drafts") if d["draft_id"] != draft["draft_id"]]
    data.write_ledger("drafts", sorted(drafts + [draft], key=lambda d: d["draft_id"]))
    return draft


def get_draft(draft_id: str) -> dict:
    draft = next((d for d in data.read_ledger("drafts") if d["draft_id"] == draft_id), None)
    if draft is None:
        raise ActionError(f"Unknown draft {draft_id}")
    return draft


def list_drafts(status: str | None = None) -> list[dict]:
    return [d for d in data.read_ledger("drafts") if status is None or d["status"] == status]


def _new_draft(action_type: str, record: dict, summary: str, reason: str, impact: str, **extra) -> dict:
    # Re-proposing the same action returns the pending draft instead of a duplicate.
    for d in list_drafts("proposed"):
        if d["type"] == action_type and d["record"] == record:
            return d
    drafts = data.read_ledger("drafts")
    draft = {
        "draft_id": _next_id("D", [d["draft_id"] for d in drafts]),
        "type": action_type,
        "status": "proposed",
        "created_at": _now(),
        "summary": summary,
        "reason": reason,
        "impact": impact,
        "record": record,
        "action_id": None,
        **extra,
    }
    _save_draft(draft)
    _audit("proposed", draft, actor="agent", details=reason)
    return draft


def _open_findings(plan_id: str) -> list[dict]:
    return [f for f in engine.reconcile_plan(plan_id)["findings"] if f["status"] == "open"]


# ---------- proposals (safe: they only create drafts) ----------

def propose_make_good_invoice(plan_id: str, amount: float, reason: str, period_start: str | None = None) -> dict:
    plan = data.get_plan(plan_id)
    if plan is None:
        raise ActionError(f"Unknown plan {plan_id}")
    if amount <= 0:
        raise ActionError("Amount must be positive")

    shortfalls = [f for f in _open_findings(plan_id) if f["delta"] < 0]
    if period_start is None:
        matches = [f for f in shortfalls if abs(-f["delta"] - amount) <= engine.TOLERANCE] or shortfalls
        if len(matches) != 1:
            raise ActionError(
                f"Specify period_start; open shortfall periods on {plan_id}: "
                f"{[f['period_start'] for f in shortfalls] or 'none'}"
            )
        period_start = matches[0]["period_start"]
    finding = next((f for f in shortfalls if f["period_start"] == period_start), None)
    if finding is None:
        raise ActionError(f"No open shortfall on {plan_id} for period starting {period_start}")
    if amount - (-finding["delta"]) > engine.TOLERANCE:
        raise ActionError(
            f"Amount {amount} exceeds the open shortfall of {-finding['delta']} {plan['currency']} for {period_start}"
        )

    issue = config.AS_OF_DATE
    record = {
        "plan_id": plan_id,
        "customer_name": plan["customer_name"],
        "issue_date": issue.isoformat(),
        "due_date": (issue + timedelta(days=30)).isoformat(),
        "amount_invoiced": round(amount, 2),
        "currency": plan["currency"],
        "status": "unpaid",
        "description": f"Make-good: {reason}",
        "period_start": period_start,
    }
    remaining = round(-finding["delta"] - amount, 2)
    return _new_draft(
        "make_good_invoice", record,
        summary=f"Make-good invoice {amount:,.2f} {plan['currency']} on {plan_id} for period {period_start}",
        reason=reason,
        impact=f"{finding['finding_id']}: open shortfall {-finding['delta']:,.2f} → {remaining:,.2f} {plan['currency']}",
        resolves_finding=finding["finding_id"],
    )


def propose_credit_memo(invoice_id: str, amount: float, reason: str) -> dict:
    invoice = next((i for i in data.get_invoices() if i["invoice_id"] == invoice_id), None)
    if invoice is None:
        raise ActionError(f"Unknown invoice {invoice_id}")
    if not invoice.get("plan_id"):
        raise ActionError(f"{invoice_id} has no plan; link it to a plan before crediting")
    if amount <= 0:
        raise ActionError("Amount must be positive")

    result = engine.reconcile_plan(invoice["plan_id"])
    period = next((p for p in result["periods"] if invoice_id in p["invoice_ids"]), None)
    if period is None or period["delta"] <= engine.TOLERANCE:
        detail = f" (net {period['net']:,.2f} vs expected {period['expected']:,.2f}; {period['status']})" if period else ""
        raise ActionError(f"No open overbilling on {invoice_id}{detail}. A credit memo would create underbilling.")
    if amount - period["delta"] > engine.TOLERANCE:
        raise ActionError(f"Amount {amount} exceeds the overbilled amount {period['delta']} {period['currency']}")

    record = {
        "plan_id": invoice["plan_id"],
        "invoice_id": invoice_id,
        "amount": round(amount, 2),
        "currency": period["currency"],
        "issue_date": config.AS_OF_DATE.isoformat(),
        "reason": reason,
    }
    return _new_draft(
        "credit_memo", record,
        summary=f"Credit memo {amount:,.2f} {period['currency']} on {invoice_id}",
        reason=reason,
        impact=f"{invoice['plan_id']} period {period['period_start']}: overbilled "
        f"{period['delta']:,.2f} → {period['delta'] - amount:,.2f} {period['currency']}",
        resolves_finding=f"F-{invoice['plan_id']}-{period['period_start']}",
    )


def propose_plan_amendment(plan_id: str, change_set: dict, reason: str) -> dict:
    plan = data.get_plan(plan_id)
    if plan is None:
        raise ActionError(f"Unknown plan {plan_id}")
    if not change_set:
        raise ActionError("change_set is empty")
    invalid = set(change_set) - data.AMENDABLE_FIELDS
    if invalid:
        raise ActionError(f"Cannot amend {sorted(invalid)}; allowed fields: {sorted(data.AMENDABLE_FIELDS)}")
    if "total_value" in change_set and change_set["total_value"] <= 0:
        raise ActionError("total_value must be positive")
    if "cadence" in change_set and change_set["cadence"] not in engine.MONTHS_PER_PERIOD:
        raise ActionError(f"cadence must be one of {list(engine.MONTHS_PER_PERIOD)}")

    changes = "; ".join(f"{k}: {plan.get(k)} → {v}" for k, v in change_set.items())
    record = {
        "plan_id": plan_id,
        "change_set": change_set,
        "reason": reason,
        "effective_date": config.AS_OF_DATE.isoformat(),
    }
    return _new_draft(
        "plan_amendment", record,
        summary=f"Amend {plan_id}: {changes}",
        reason=reason,
        impact=f"{plan_id} expected billing recalculated from the amended terms ({changes})",
    )


def propose_rollback(action_id: str | None = None) -> dict:
    applied = sorted(list_drafts("applied"), key=lambda d: d["action_id"])
    applied = [d for d in applied if d["type"] != "rollback"]
    if not applied:
        raise ActionError("Nothing to roll back")
    target = applied[-1] if action_id is None else next((d for d in applied if d["action_id"] == action_id), None)
    if target is None:
        raise ActionError(f"No applied action {action_id}; applied: {[d['action_id'] for d in applied]}")
    return _new_draft(
        "rollback", {"target_action_id": target["action_id"]},
        summary=f"Roll back {target['action_id']}: {target['summary']}",
        reason=f"Undo {target['action_id']}",
        impact=f"Removes {target['record_id']} from the sandbox; {target['impact'].split(':')[0]} reopens",
    )


# ---------- human decision (called only from UI buttons via the graph) ----------

def approve(draft_id: str, approver: str = "user") -> dict:
    draft = get_draft(draft_id)
    if draft["status"] != "proposed":
        raise ActionError(f"{draft_id} is {draft['status']}, not proposed")
    draft.update(status="approved", approved_by=approver, approved_at=_now())
    _save_draft(draft)
    _audit("approved", draft, actor=approver)
    return draft


def reject(draft_id: str, approver: str = "user", note: str = "") -> dict:
    draft = get_draft(draft_id)
    if draft["status"] != "proposed":
        raise ActionError(f"{draft_id} is {draft['status']}, not proposed")
    draft.update(status="rejected", rejected_by=approver, rejected_at=_now())
    _save_draft(draft)
    _audit("rejected", draft, actor=approver, details=note)
    return draft


# ---------- writes ----------

def apply(draft_id: str) -> dict:
    """Write an approved draft to the sandbox. Refuses anything not approved."""
    draft = get_draft(draft_id)
    if draft["status"] != "approved":
        raise PermissionError(f"{draft_id} is {draft['status']}; only approved drafts can be applied")

    all_drafts = data.read_ledger("drafts")
    draft["action_id"] = _next_id("A", [d.get("action_id") for d in all_drafts])

    if draft["type"] == "rollback":
        target = next(d for d in all_drafts if d["action_id"] == draft["record"]["target_action_id"])
        ledger = RECORD_LEDGER[target["type"]]
        id_field = RECORD_ID_FIELD[ledger]
        data.write_ledger(ledger, [r for r in data.read_ledger(ledger) if r[id_field] != target["record_id"]])
        target["status"] = "rolled_back"
        target["rolled_back_by"] = draft["action_id"]
        _save_draft(target)
        _audit("rolled_back", target, actor="system", details=f"by {draft['action_id']}")
        draft["record_id"] = target["record_id"]
    else:
        ledger = RECORD_LEDGER[draft["type"]]
        id_field = RECORD_ID_FIELD[ledger]
        used = [r[id_field] for r in data.read_ledger(ledger)] + [d.get("record_id") for d in all_drafts]
        record_id = _next_id(RECORD_PREFIX[ledger], used)
        rows = data.read_ledger(ledger)
        rows.append({id_field: record_id, **draft["record"], "action_id": draft["action_id"]})
        data.write_ledger(ledger, rows)
        draft["record_id"] = record_id

    draft.update(status="applied", applied_at=_now())
    _save_draft(draft)
    _audit("applied", draft, actor="system", details=f"record {draft['record_id']}")
    return draft


def reset_sandbox() -> None:
    for ledger in data.LEDGERS:
        data.write_ledger(ledger, [])
