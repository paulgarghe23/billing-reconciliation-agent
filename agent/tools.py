"""LangChain tools exposed to the LLM: thin wrappers over engine and actions.

Exactly the 8 tools from the readme. READ_TOOLS run in the investigate node,
PROPOSE_TOOLS in the propose node.
APPROVAL_TOOLS (apply, rollback) never run directly: the graph routes them to
the approval node, which pauses for the UI Approve/Reject buttons.
"""
import functools

from langchain_core.tools import tool

from . import actions, data, engine


def _safe(fn):
    """Return errors to the LLM as data instead of raising."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except (ValueError, KeyError, PermissionError) as e:
            return {"error": str(e)}
    return wrapper


# ---------- read (graph: investigate node) ----------

@tool
@_safe
def load_plan(plan_id: str) -> dict | list[dict]:
    """Read plan details (value, currency, cadence, active window, entitlements, notes, expected
    amount per period, amends/superseded_by). Use plan_id="ALL" to list every plan; the
    investigate step then reconciles all of them."""
    plans = data.get_plans()
    if plan_id.upper() == "ALL":
        return [
            {k: p.get(k) for k in ("plan_id", "customer_name", "total_value", "currency", "cadence", "start_date", "amends")}
            for p in plans
        ]
    plan = next((p for p in plans if p["plan_id"] == plan_id), None)
    if plan is None:
        raise ValueError(f"Unknown plan {plan_id}. Known plans: {[p['plan_id'] for p in plans]}")
    window = engine.plan_window(plan, plans)
    months = engine.MONTHS_PER_PERIOD[plan["cadence"]]
    return {
        **plan,
        "active_from": window["start"].isoformat(),
        "active_until": window["end"].isoformat(),
        "superseded_by": window["superseded_by"],
        "expected_per_period": round(plan["total_value"] * months / engine.TERM_MONTHS, 2),
    }


@tool
@_safe
def query_invoices(
    plan_id: str | None = None,
    customer: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    status: str | None = None,
) -> list[dict]:
    """Filter invoices (source data + sandbox) by plan_id, customer name (partial match),
    issue date range (YYYY-MM-DD, inclusive) and status (paid/unpaid). Use plan_id="" for orphans."""
    rows = data.get_invoices()
    if plan_id is not None:
        rows = [i for i in rows if i["plan_id"] == plan_id]
    if customer:
        rows = [i for i in rows if customer.lower() in i["customer_name"].lower()]
    if date_from:
        rows = [i for i in rows if i["issue_date"] >= date_from]
    if date_to:
        rows = [i for i in rows if i["issue_date"] <= date_to]
    if status:
        rows = [i for i in rows if i["status"] == status]
    return sorted(rows, key=lambda i: i["issue_date"])


@tool
@_safe
def fx_convert(amount: float, from_ccy: str, to_ccy: str, on_date: str) -> dict:
    """Convert an amount between currencies using the latest rate on or before on_date (YYYY-MM-DD)."""
    return engine.fx_convert(amount, from_ccy, to_ccy, on_date)


# ---------- propose (creates drafts only, writes nothing) ----------

@tool
@_safe
def propose_make_good_invoice(plan_id: str, amount: float, reason: str, period_start: str | None = None) -> dict:
    """Draft a make-good invoice to recover missed or underbilled revenue. Use the amount and
    period_start from the finding's suggested_action. Creates a draft only."""
    return actions.propose_make_good_invoice(plan_id, amount, reason, period_start)


@tool
@_safe
def propose_credit_memo(invoice_id: str, amount: float, reason: str) -> dict:
    """Draft a credit memo against an overbilled invoice. Refused if the invoice is not overbilled
    (e.g. already credited). Creates a draft only."""
    return actions.propose_credit_memo(invoice_id, amount, reason)


@tool
@_safe
def propose_plan_amendment(plan_id: str, change_set: dict, reason: str) -> dict:
    """Draft a plan amendment when the agreement itself changed. change_set may contain
    total_value, currency, cadence, entitlements, notes. Creates a draft only."""
    return actions.propose_plan_amendment(plan_id, change_set, reason)


# ---------- approval required (routed to the approval node, never executed here) ----------

@tool
def apply(action_draft: str) -> dict:
    """Request to apply a proposed draft (pass its draft_id, e.g. "D-001") to the sandbox.
    The user must click Approve in the UI; you will receive the outcome (applied or rejected)."""
    raise PermissionError("apply must go through the approval node")


@tool
def rollback(action_id: str | None = None) -> dict:
    """Request to undo an applied action (default: the last one). The user must click Approve
    in the UI; you will receive the outcome."""
    raise PermissionError("rollback must go through the approval node")


READ_TOOLS = [load_plan, query_invoices, fx_convert]
PROPOSE_TOOLS = [propose_make_good_invoice, propose_credit_memo, propose_plan_amendment]
APPROVAL_TOOLS = [apply, rollback]

ALL_TOOLS = READ_TOOLS + PROPOSE_TOOLS + APPROVAL_TOOLS  # exactly the 8 readme tools
READ_TOOL_NAMES = {t.name for t in READ_TOOLS}
PROPOSE_TOOL_NAMES = {t.name for t in PROPOSE_TOOLS}
APPROVAL_TOOL_NAMES = {t.name for t in APPROVAL_TOOLS}
TOOLS_BY_NAME = {t.name: t for t in READ_TOOLS + PROPOSE_TOOLS}  # approval tools deliberately excluded
