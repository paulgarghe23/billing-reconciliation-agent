"""LangGraph flow: answer → (investigate | propose | approve → explain).

Routing is deterministic on the tool name the LLM called. The only path to a
sandbox write is the approve node, which pauses with interrupt() and resumes
only with an explicit button decision for that exact draft.
"""
import json
import operator
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import interrupt

from . import actions, config, data, engine
from .prompts import EXPLAIN_PROMPT, SYSTEM_PROMPT
from .tools import (ALL_TOOLS, APPROVAL_TOOL_NAMES, PROPOSE_TOOL_NAMES,
                    READ_TOOL_NAMES, TOOLS_BY_NAME)


class State(TypedDict):
    messages: Annotated[list, add_messages]
    focus_plans: list[str]
    findings: dict
    pending_draft: dict | None
    trace: Annotated[list, operator.add]


def _dump(obj) -> str:
    return json.dumps(obj, default=str)


def _last_call(state: State) -> dict:
    return state["messages"][-1].tool_calls[0]


def _step(node: str, detail: str, **extra) -> list[dict]:
    """One reasoning-trace entry. `detail` is plain language for the user; extra keys are for debugging."""
    return [{"node": node, "detail": detail, **extra}]


def _describe_call(call: dict) -> str:
    """Plain-language description of what the agent decided to do next."""
    a = call["args"]
    name = call["name"]
    if name == "load_plan":
        return "Reviewing all billing plans" if str(a.get("plan_id", "")).upper() == "ALL" else f"Looking up plan {a.get('plan_id')}"
    if name == "query_invoices":
        about = a.get("plan_id") or a.get("customer") or ("invoices without a plan" if a.get("plan_id") == "" else "all customers")
        return f"Searching invoices for {about}"
    if name == "fx_convert":
        return f"Converting {a.get('amount'):,} {a.get('from_ccy')} to {a.get('to_ccy')} at the {a.get('on_date')} rate"
    if name == "propose_make_good_invoice":
        return f"Preparing a make-good invoice for plan {a.get('plan_id')}"
    if name == "propose_credit_memo":
        return f"Preparing a credit memo on invoice {a.get('invoice_id')}"
    if name == "propose_plan_amendment":
        return f"Preparing an amendment to plan {a.get('plan_id')}"
    if name == "apply":
        return "Asking for your approval"
    if name == "rollback":
        return "Asking for your approval to undo a previous action"
    return "Working on it"


# ---------- nodes ----------

def make_answer_node(llm):
    model = llm.bind_tools(ALL_TOOLS, parallel_tool_calls=False)

    def answer(state: State) -> dict:
        pending = state.get("pending_draft")
        system = SYSTEM_PROMPT.format(
            as_of=config.AS_OF_DATE.isoformat(),
            focus=", ".join(state.get("focus_plans") or []) or "none",
            pending=f"{pending['draft_id']} ({pending['summary']})" if pending else "none",
        )
        reply = model.invoke([SystemMessage(system)] + state["messages"])
        trace = []
        last = state["messages"][-1]
        if isinstance(last, HumanMessage):
            trace += _step("question", last.content[:120])
        if reply.tool_calls:
            call = reply.tool_calls[0]
            trace += _step("answer", _describe_call(call), tool=call["name"], args=call["args"])
        else:
            trace += _step("answer", "Answered")
        return {"messages": [reply], "trace": trace}

    return answer


def investigate(state: State) -> dict:
    """Run a read tool and attach the engine's reconciliation for every plan it touched."""
    call = _last_call(state)
    result = TOOLS_BY_NAME[call["name"]].invoke(call["args"])

    plan_ids = set()
    args = call["args"]
    if call["name"] == "load_plan" and str(args.get("plan_id", "")).upper() == "ALL":
        plan_ids = {p["plan_id"] for p in data.get_plans()}
    elif args.get("plan_id"):
        plan_ids = {args["plan_id"]}
    elif isinstance(result, list):
        plan_ids = {r["plan_id"] for r in result if r.get("plan_id")}
    plan_ids &= {p["plan_id"] for p in data.get_plans()}

    output = {"result": result}
    findings = dict(state.get("findings") or {})
    if call["name"] == "load_plan" and str(args.get("plan_id", "")).upper() == "ALL":
        scan = engine.scan_all()
        output["reconciliation"] = scan
        findings.update({f["finding_id"]: f for f in scan["findings"]})
    elif plan_ids:
        output["reconciliation"] = {pid: engine.reconcile_plan(pid) for pid in sorted(plan_ids)}
        for rec in output["reconciliation"].values():
            findings.update({f["finding_id"]: f for f in rec["findings"]})
        orphans = [o for o in engine.find_orphans() if set(o["candidate_plans"]) & plan_ids]
        if orphans:
            output["orphan_invoices"] = orphans
            findings.update({o["finding_id"]: o for o in orphans})

    if call["name"] == "fx_convert":
        detail = "Couldn't convert: no exchange rate for that date" if "error" in result else \
            f"Converted: {result['converted']:,} {result['to_ccy']} (rate {result['rate']} from {result['rate_date']})"
    elif plan_ids:
        checked = [f for f in findings.values() if f.get("plan_id") in plan_ids]
        n_open = sum(1 for f in checked if f["status"] == "open")
        n_resolved = sum(1 for f in checked if f["status"] == "resolved")
        n_orphans = sum(1 for f in findings.values() if f["type"] == "orphan_invoice"
                        and set(f["candidate_plans"]) & plan_ids)
        detail = f"Checked {', '.join(sorted(plan_ids))}: {n_open} open issue(s)"
        if n_resolved:
            detail += f", {n_resolved} already corrected"
        if n_orphans:
            detail += f", {n_orphans} invoice(s) without a plan to review"
    elif isinstance(result, dict) and "error" in result:
        detail = f"Couldn't find it: {result['error']}"
    else:
        detail = f"Found {len(result)} record(s)" if isinstance(result, list) else "Looked it up"
    return {
        "messages": [ToolMessage(_dump(output), tool_call_id=call["id"])],
        "focus_plans": sorted(plan_ids) or state.get("focus_plans", []),
        "findings": findings,
        "trace": _step("investigate", detail, tool=call["name"], args=call["args"]),
    }


def propose(state: State) -> dict:
    """Create a draft (validated by the engine). Writes nothing to the sandbox ledgers."""
    call = _last_call(state)
    result = TOOLS_BY_NAME[call["name"]].invoke(call["args"])
    ok = "draft_id" in result
    return {
        "messages": [ToolMessage(_dump(result), tool_call_id=call["id"])],
        "pending_draft": result if ok else state.get("pending_draft"),
        "trace": _step("propose", f"Drafted: {result['summary']}" if ok else f"Not drafted: {result.get('error')}",
                       tool=call["name"], args=call["args"]),
    }


def approve(state: State) -> dict:
    """Human approval gate. Pauses the graph; only an explicit button decision resumes it."""
    call = _last_call(state)
    try:
        if call["name"] == "rollback":
            draft = actions.propose_rollback(call["args"].get("action_id"))
        else:
            draft = actions.get_draft(call["args"].get("action_draft", ""))
        if draft["status"] != "proposed":
            raise actions.ActionError(f"{draft['draft_id']} is {draft['status']}, nothing to approve")
    except actions.ActionError as e:
        return {
            "messages": [ToolMessage(_dump({"error": str(e)}), tool_call_id=call["id"])],
            "trace": _step("approve", f"Nothing to approve: {e}"),
        }

    decision = interrupt({"type": "approval", "draft": draft})

    approved = (
        isinstance(decision, dict)
        and decision.get("draft_id") == draft["draft_id"]
        and decision.get("decision") == "approve"
        and decision.get("source") == "button"
    )
    if approved:
        actions.approve(draft["draft_id"], approver="user (Approve button)")
        applied = actions.apply(draft["draft_id"])
        log = data.read_ledger("audit_log")
        outcome = {"status": "applied", "draft": applied, "audit_entries": log[-3:]}
        if draft["type"] == "rollback":
            detail = f"You approved: {draft['summary']}. {applied['record_id']} removed"
        else:
            detail = f"You approved: {draft['summary']}. Saved as {applied['record_id']}"
    else:
        actions.reject(draft["draft_id"], approver="user (Reject button)")
        outcome = {"status": "rejected", "draft": actions.get_draft(draft["draft_id"]),
                   "note": "Nothing was written to the sandbox."}
        detail = f"You rejected: {draft['summary']}. Nothing was changed"

    if outcome["status"] == "applied" and draft.get("resolves_finding"):
        plan_id = draft["record"].get("plan_id")
        if plan_id:
            outcome["reconciliation_after"] = engine.reconcile_plan(plan_id)["totals"]

    return {
        "messages": [ToolMessage(_dump(outcome), tool_call_id=call["id"])],
        "pending_draft": None,
        "trace": _step("approve", detail, tool=call["name"], args=call["args"]),
    }


def make_explain_node(llm):
    def explain(state: State) -> dict:
        reply = llm.invoke([SystemMessage(EXPLAIN_PROMPT)] + state["messages"])
        return {"messages": [AIMessage(reply.content)], "trace": _step("explain", "Explained what was done and why")}

    return explain


# ---------- routing ----------

def route_from_answer(state: State) -> str:
    last = state["messages"][-1]
    if not getattr(last, "tool_calls", None):
        return END
    name = last.tool_calls[0]["name"]
    if name in READ_TOOL_NAMES:
        return "investigate"
    if name in PROPOSE_TOOL_NAMES:
        return "propose"
    if name in APPROVAL_TOOL_NAMES:
        return "approve"
    return END


def route_from_approve(state: State) -> str:
    # Gate refused before pausing (e.g. unknown draft): let the LLM recover.
    return "answer" if '"error"' in state["messages"][-1].content else "explain"


def build_graph(llm=None, checkpointer=None):
    if llm is None:
        from langchain_openai import ChatOpenAI
        llm = ChatOpenAI(model=config.OPENAI_MODEL, temperature=0)

    g = StateGraph(State)
    g.add_node("answer", make_answer_node(llm))
    g.add_node("investigate", investigate)
    g.add_node("propose", propose)
    g.add_node("approve", approve)
    g.add_node("explain", make_explain_node(llm))

    g.add_edge(START, "answer")
    g.add_conditional_edges("answer", route_from_answer, ["investigate", "propose", "approve", END])
    g.add_edge("investigate", "answer")
    g.add_edge("propose", "answer")
    g.add_conditional_edges("approve", route_from_approve, ["answer", "explain"])
    g.add_edge("explain", END)
    return g.compile(checkpointer=checkpointer or MemorySaver())
