import pytest

from agent import config, data, engine


@pytest.fixture(autouse=True)
def tmp_sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SANDBOX_DIR", tmp_path)
    return tmp_path


def open_findings(plan_id, as_of="2025-10-31"):
    return [f for f in engine.reconcile_plan(plan_id, as_of)["findings"] if f["status"] == "open"]


def test_fx_convert():
    assert engine.fx_convert(25000, "EUR", "USD", "2025-09-12")["converted"] == 27000
    assert engine.fx_convert(27000, "USD", "EUR", "2025-09-30")["converted"] == 25000
    with pytest.raises(ValueError):
        engine.fx_convert(100, "EUR", "USD", "2025-01-01")


def test_northwind_missing_september():
    [f] = open_findings("P-101")
    assert (f["type"], f["period_start"], f["delta"]) == ("missing_invoice", "2025-09-01", -8000)
    assert f["suggested_action"]["amount"] == 8000
    assert any("I-9008" in e for e in f["evidence"]) and any("I-9010" in e for e in f["evidence"])


def test_contoso_original_plan_underbilled():
    [f] = open_findings("P-107")
    assert (f["type"], f["delta"]) == ("underbilled", -2500)
    assert "I-9110" in " ".join(f["evidence"])


def test_contoso_amendment_fx_already_credited():
    result = engine.reconcile_plan("P-107-A1", "2025-10-31")
    [f] = result["findings"]
    assert (f["type"], f["status"], f["net"]) == ("corrected", "resolved", 25000)
    assert "CM-300" in " ".join(f["evidence"])


def test_fabrikam_underbilled_with_amendment_alternative():
    [f] = open_findings("P-110")
    assert f["delta"] == -20000
    assert f["unbilled_entitlements"] == ["Analytics", "Consulting"]
    assert f["alternative_action"]["change_set"] == {"total_value": 100000}


def test_orphan_invoice_linked_to_amendment():
    [f] = engine.find_orphans("2025-10-31")
    assert (f["finding_id"], f["candidate_plans"]) == ("F-ORPHAN-I-9202", ["P-107-A1"])


def test_scan_all_totals():
    summary = engine.scan_all("2025-10-31")["summary"]
    assert summary["open_underbilled"] == 30500
    assert summary["open_overbilled"] == 0


def test_later_as_of_flags_november():
    periods = [f["period_start"] for f in open_findings("P-101", "2025-12-31")]
    assert periods == ["2025-09-01", "2025-11-01"]


def test_sandbox_make_good_resolves_gap():
    data.write_ledger("invoices", [{
        "invoice_id": "INV-MG-001", "plan_id": "P-101", "customer_name": "Northwind Ltd",
        "issue_date": "2025-10-31", "amount_invoiced": 8000, "currency": "USD",
        "status": "unpaid", "description": "Make-good", "period_start": "2025-09-01",
    }])
    assert open_findings("P-101") == []


def test_sandbox_amendment_resolves_fabrikam():
    data.write_ledger("plan_amendments", [
        {"amendment_id": "AM-001", "plan_id": "P-110", "change_set": {"total_value": 100000}}
    ])
    assert open_findings("P-110") == []
