import pytest

from agent import actions, config, data, engine


@pytest.fixture(autouse=True)
def tmp_sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SANDBOX_DIR", tmp_path)


def open_ids(plan_id):
    return [f["finding_id"] for f in engine.reconcile_plan(plan_id)["findings"] if f["status"] == "open"]


def test_make_good_full_lifecycle():
    draft = actions.propose_make_good_invoice("P-101", 8000, "Missing September")
    assert draft["record"]["period_start"] == "2025-09-01"
    assert data.read_ledger("invoices") == []  # proposing writes nothing

    actions.approve(draft["draft_id"])
    applied = actions.apply(draft["draft_id"])
    assert (applied["action_id"], applied["record_id"]) == ("A-001", "INV-MG-001")
    assert open_ids("P-101") == []

    rollback = actions.propose_rollback()
    actions.approve(rollback["draft_id"])
    actions.apply(rollback["draft_id"])
    assert open_ids("P-101") == ["F-P-101-2025-09-01"]
    assert actions.get_draft(draft["draft_id"])["status"] == "rolled_back"

    events = [e["event"] for e in data.read_ledger("audit_log")]
    assert events == ["proposed", "approved", "applied", "proposed", "approved", "rolled_back", "applied"]


def test_apply_without_approval_is_refused():
    draft = actions.propose_make_good_invoice("P-101", 8000, "Missing September")
    with pytest.raises(PermissionError):
        actions.apply(draft["draft_id"])
    actions.reject(draft["draft_id"])
    with pytest.raises(PermissionError):
        actions.apply(draft["draft_id"])
    assert data.read_ledger("invoices") == []


def test_rollback_needs_approval_too():
    draft = actions.propose_make_good_invoice("P-101", 8000, "Missing September")
    actions.approve(draft["draft_id"])
    actions.apply(draft["draft_id"])
    rollback = actions.propose_rollback()
    with pytest.raises(PermissionError):
        actions.apply(rollback["draft_id"])
    assert len(data.read_ledger("invoices")) == 1


def test_cannot_approve_twice():
    draft = actions.propose_make_good_invoice("P-101", 8000, "Missing September")
    actions.approve(draft["draft_id"])
    with pytest.raises(actions.ActionError):
        actions.approve(draft["draft_id"])


def test_duplicate_credit_memo_blocked_on_already_corrected_invoice():
    with pytest.raises(actions.ActionError, match="No open overbilling"):
        actions.propose_credit_memo("I-9123", 2000, "FX overbilling")


def test_invalid_proposals_rejected():
    with pytest.raises(actions.ActionError):
        actions.propose_make_good_invoice("P-101", 9000, "Too much")
    with pytest.raises(actions.ActionError):
        actions.propose_make_good_invoice("NOPE", 100, "Unknown plan")
    with pytest.raises(actions.ActionError):
        actions.propose_plan_amendment("P-110", {"customer_name": "X"}, "Not amendable")


def test_amendment_resolves_fabrikam():
    draft = actions.propose_plan_amendment("P-110", {"total_value": 100000}, "Analytics dropped")
    actions.approve(draft["draft_id"])
    actions.apply(draft["draft_id"])
    assert open_ids("P-110") == []
    assert data.get_plan("P-110")["total_value"] == 100000


def test_reproposing_returns_same_draft():
    a = actions.propose_make_good_invoice("P-101", 8000, "Missing September")
    b = actions.propose_make_good_invoice("P-101", 8000, "Missing September")
    assert a["draft_id"] == b["draft_id"]
