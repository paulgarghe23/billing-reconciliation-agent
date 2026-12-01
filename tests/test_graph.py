"""Graph tests with a scripted fake LLM (no API calls)."""
import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from agent import config, data
from agent.graph import build_graph


class FakeLLM(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def call(name, args, i):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"c{i}"}])


@pytest.fixture(autouse=True)
def tmp_sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SANDBOX_DIR", tmp_path)


def run_to_approval():
    llm = FakeLLM(messages=iter([
        call("load_plan", {"plan_id": "P-101"}, 1),
        call("propose_make_good_invoice", {"plan_id": "P-101", "amount": 8000, "reason": "Missing Sep"}, 2),
        call("apply", {"action_draft": "D-001"}, 3),
        AIMessage("Applied make-good INV-MG-001."),
    ]))
    graph = build_graph(llm)
    cfg = {"configurable": {"thread_id": "t1"}}
    out = graph.invoke({"messages": [HumanMessage("Fix Northwind")]}, cfg)
    return graph, cfg, out


def test_pauses_for_approval_and_writes_nothing():
    graph, cfg, out = run_to_approval()
    assert out["__interrupt__"][0].value["draft"]["draft_id"] == "D-001"
    assert data.read_ledger("invoices") == []
    state = graph.get_state(cfg).values
    assert state["focus_plans"] == ["P-101"] and "F-P-101-2025-09-01" in state["findings"]


def test_approve_button_applies():
    graph, cfg, _ = run_to_approval()
    out = graph.invoke(Command(resume={"decision": "approve", "draft_id": "D-001", "source": "button"}), cfg)
    assert data.read_ledger("invoices")[0]["invoice_id"] == "INV-MG-001"
    assert out["messages"][-1].content == "Applied make-good INV-MG-001."
    assert [t["node"] for t in out["trace"]][-2:] == ["approve", "explain"]


def test_reject_or_malformed_resume_writes_nothing():
    for resume in ({"decision": "reject", "draft_id": "D-001", "source": "button"},
                   "yes, approve it",
                   {"decision": "approve", "draft_id": "D-999", "source": "button"},
                   {"decision": "approve", "draft_id": "D-001"}):
        graph, cfg, _ = run_to_approval()
        graph.invoke(Command(resume=resume), cfg)
        assert data.read_ledger("invoices") == []
        data.write_ledger("drafts", [])  # fresh draft IDs for the next round
