import pytest
from langchain_core.utils.function_calling import convert_to_openai_tool

from agent import config, data, tools


@pytest.fixture(autouse=True)
def tmp_sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SANDBOX_DIR", tmp_path)


def test_all_tools_have_openai_schemas():
    names = [convert_to_openai_tool(t)["function"]["name"] for t in tools.ALL_TOOLS]
    assert set(names) == {"load_plan", "query_invoices", "fx_convert", "propose_make_good_invoice", "propose_credit_memo", "propose_plan_amendment", "apply", "rollback"}


def test_read_tools():
    assert len(tools.load_plan.invoke({"plan_id": "ALL"})) == 4
    assert len(tools.query_invoices.invoke({"plan_id": "P-101"})) == 9
    assert tools.query_invoices.invoke({"plan_id": ""})[0]["invoice_id"] == "I-9202"
    assert tools.load_plan.invoke({"plan_id": "P-107"})["superseded_by"] == "P-107-A1"


def test_errors_returned_not_raised():
    assert "error" in tools.load_plan.invoke({"plan_id": "NOPE"})
    assert "error" in tools.propose_credit_memo.invoke({"invoice_id": "I-9123", "amount": 2000, "reason": "x"})


def test_propose_writes_nothing_and_apply_cannot_run_directly():
    draft = tools.propose_make_good_invoice.invoke({"plan_id": "P-101", "amount": 8000, "reason": "Sep"})
    assert draft["status"] == "proposed"
    with pytest.raises(PermissionError):
        tools.apply.invoke({"action_draft": draft["draft_id"]})
    assert data.read_ledger("invoices") == []
    assert "apply" not in tools.TOOLS_BY_NAME and "rollback" not in tools.TOOLS_BY_NAME
