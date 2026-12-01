"""Deterministic reconciliation engine: expected billing schedule vs invoices.

All money calculations live here, so the LLM only has to pick tools and
explain results. Every finding carries its evidence and calculation text.
"""
import calendar
from datetime import date, timedelta

from . import config, data

MONTHS_PER_PERIOD = {"Monthly": 1, "Quarterly": 3, "Annual": 12}
TERM_MONTHS = 12  # every plan is assumed to be a 12-month term
GRACE_DAYS = 15  # an invoice may be issued up to 15 days after its period ends
TOLERANCE = 0.01


def _date(value) -> date:
    return value if isinstance(value, date) else date.fromisoformat(value)


def _money(x: float) -> str:
    return f"{x:,.0f}" if float(x).is_integer() else f"{x:,.2f}"


def add_months(d: date, n: int) -> date:
    index = d.month - 1 + n
    year, month = d.year + index // 12, index % 12 + 1
    return date(year, month, min(d.day, calendar.monthrange(year, month)[1]))


def fx_convert(amount: float, from_ccy: str, to_ccy: str, on_date) -> dict:
    """Convert using the latest rate on or before on_date (reverse pair allowed)."""
    on = _date(on_date)
    result = {"amount": amount, "from_ccy": from_ccy, "to_ccy": to_ccy}
    if from_ccy == to_ccy:
        return {**result, "rate": 1.0, "rate_date": None, "converted": round(amount, 2)}

    best = None
    for r in data.get_fx_rates():
        rate_date = _date(r["date"])
        pair = (r["from_currency"], r["to_currency"])
        if rate_date > on:
            continue
        if pair == (from_ccy, to_ccy):
            rate = r["rate"]
        elif pair == (to_ccy, from_ccy):
            rate = 1 / r["rate"]
        else:
            continue
        if best is None or rate_date > best[0]:
            best = (rate_date, rate)
    if best is None:
        raise ValueError(f"No {from_ccy}->{to_ccy} rate on or before {on.isoformat()}")

    rate_date, rate = best
    return {
        **result,
        "rate": round(rate, 6),
        "rate_date": rate_date.isoformat(),
        "converted": round(amount * rate, 2),
    }


def plan_window(plan: dict, plans: list[dict]) -> dict:
    """Active window of a plan: 12-month term, cut short by any amendment that supersedes it."""
    start = _date(plan["start_date"])
    end = add_months(start, TERM_MONTHS)
    superseded_by = None
    for other in plans:
        if other.get("amends") == plan["plan_id"] and _date(other["start_date"]) < end:
            end, superseded_by = _date(other["start_date"]), other["plan_id"]
    return {"start": start, "end": end, "superseded_by": superseded_by}


def build_schedule(plan: dict, plans: list[dict], as_of: date):
    """Billing periods that have started by as_of, each with its expected amount."""
    window = plan_window(plan, plans)
    months = MONTHS_PER_PERIOD[plan["cadence"]]
    expected = round(plan["total_value"] * months / TERM_MONTHS, 2)
    periods, dropped = [], []
    k = 0
    while True:
        start = add_months(window["start"], k * months)
        end = add_months(window["start"], (k + 1) * months)
        if start >= window["end"] or start > as_of:
            break
        if end > window["end"]:  # partial period left over after a supersession
            dropped.append((start, window["end"]))
            break
        periods.append({"period_start": start, "period_end": end, "expected": expected, "invoices": []})
        k += 1
    return window, periods, dropped


def _match_invoices(periods: list[dict], invoices: list[dict]) -> list[dict]:
    """Attach each invoice to one period; return invoices that fit no period."""
    unmatched = []
    for inv in sorted(invoices, key=lambda i: i["issue_date"]):
        issued = _date(inv["issue_date"])
        target = None
        if inv.get("period_start"):  # make-good invoices name their period explicitly
            target = next((p for p in periods if p["period_start"] == _date(inv["period_start"])), None)
        if target is None:
            target = next((p for p in periods if p["period_start"] <= issued < p["period_end"]), None)
        if target is None:  # billed in arrears, shortly after the period ended
            late = [
                p for p in periods
                if not p["invoices"] and p["period_end"] <= issued < p["period_end"] + timedelta(days=GRACE_DAYS)
            ]
            target = late[-1] if late else None
        (target["invoices"] if target else unmatched).append(inv)
    return unmatched


def _evaluate_period(plan: dict, period: dict, memos: list[dict], as_of: date) -> dict:
    ccy = plan["currency"]
    billed = credited = 0.0
    fx_mismatch = False
    evidence = []
    for inv in period["invoices"]:
        fx = fx_convert(inv["amount_invoiced"], inv["currency"], ccy, inv["issue_date"])
        billed += fx["converted"]
        line = (
            f"{inv['invoice_id']}: {_money(inv['amount_invoiced'])} {inv['currency']} "
            f"issued {inv['issue_date']}, {inv['status']}, \"{inv['description']}\""
        )
        if inv["currency"] != ccy:
            fx_mismatch = True
            line += (
                f"; billed in {inv['currency']} on a {ccy} plan: "
                f"{_money(inv['amount_invoiced'])} × {fx['rate']} ({fx['rate_date']}) = {_money(fx['converted'])} {ccy}"
            )
        evidence.append(line)
        for memo in memos:
            if memo["invoice_id"] == inv["invoice_id"]:
                m = fx_convert(memo["amount"], memo["currency"], ccy, memo["issue_date"])
                credited += m["converted"]
                evidence.append(
                    f"{memo['memo_id']}: credit memo {_money(memo['amount'])} {memo['currency']} "
                    f"on {inv['invoice_id']}, issued {memo['issue_date']} ({memo['reason']})"
                )

    billed, credited = round(billed, 2), round(credited, 2)
    net = round(billed - credited, 2)
    delta = round(net - period["expected"], 2)
    due = period["period_end"] + timedelta(days=GRACE_DAYS) <= as_of

    if not period["invoices"]:
        status = "missing" if due else "upcoming"
    elif abs(delta) <= TOLERANCE:
        status = "corrected" if (credited or fx_mismatch) else "ok"
    elif delta < 0:
        status = "underbilled"
    else:
        status = "overbilled"

    return {
        "period_start": period["period_start"].isoformat(),
        "period_end": period["period_end"].isoformat(),
        "expected": period["expected"],
        "billed": billed,
        "credited": credited,
        "net": net,
        "delta": delta,
        "currency": ccy,
        "status": status,
        "invoice_ids": [i["invoice_id"] for i in period["invoices"]],
        "evidence": evidence,
    }


def _plan_summary(plan: dict, window: dict) -> dict:
    months = MONTHS_PER_PERIOD[plan["cadence"]]
    return {
        "plan_id": plan["plan_id"],
        "customer": plan["customer_name"],
        "total_value": plan["total_value"],
        "currency": plan["currency"],
        "cadence": plan["cadence"],
        "periods_per_year": TERM_MONTHS // months,
        "expected_per_period": round(plan["total_value"] * months / TERM_MONTHS, 2),
        "start_date": window["start"].isoformat(),
        "end_date": window["end"].isoformat(),
        "amends": plan.get("amends"),
        "superseded_by": window["superseded_by"],
        "entitlements": plan["entitlements"],
        "notes": plan.get("notes", ""),
        "applied_amendments": plan.get("applied_amendments", []),
    }


def _finding(plan: dict, summary: dict, row: dict, as_of: date, neighbours: list[str]) -> dict | None:
    ccy = row["currency"]
    expected_txt = (
        f"{_money(plan['total_value'])} {ccy} ÷ {summary['periods_per_year']} = "
        f"{_money(row['expected'])} {ccy} expected for {row['period_start']} → {row['period_end']}"
    )
    billed_txt = f"billed {_money(row['billed'])} {ccy} ({', '.join(row['invoice_ids'])})"
    if row["credited"]:
        billed_txt += f" − credited {_money(row['credited'])} {ccy}"
    billed_txt += f" = net {_money(row['net'])} {ccy}"

    finding = {
        "finding_id": f"F-{plan['plan_id']}-{row['period_start']}",
        "plan_id": plan["plan_id"],
        "customer": plan["customer_name"],
        **{k: row[k] for k in ("period_start", "period_end", "expected", "billed", "credited", "net", "delta", "currency")},
        "evidence": [
            f"Plan {plan['plan_id']}: {_money(plan['total_value'])} {ccy}, {plan['cadence']}, "
            f"{summary['start_date']} → {summary['end_date']}, entitlements {', '.join(plan['entitlements'])}"
        ] + row["evidence"],
        "plan_notes": plan.get("notes", ""),
        "suggested_action": None,
        "alternative_action": None,
    }
    make_good = {
        "type": "make_good_invoice",
        "plan_id": plan["plan_id"],
        "amount": abs(row["delta"]),
        "currency": ccy,
        "period_start": row["period_start"],
    }

    if row["status"] == "missing":
        finding.update(
            type="missing_invoice",
            status="open",
            calculation=f"{expected_txt}; no invoice issued, and the period ended {row['period_end']} "
            f"(+{GRACE_DAYS}-day grace) before as-of {as_of.isoformat()}; shortfall {_money(-row['delta'])} {ccy}.",
            suggested_action={**make_good, "reason": f"Missing billing for period {row['period_start']} → {row['period_end']}"},
        )
        finding["evidence"] += neighbours
    elif row["status"] == "underbilled":
        described = " ".join(e.lower() for e in row["evidence"])
        unbilled = [e for e in plan["entitlements"] if e.lower() not in described]
        calc = f"{expected_txt}; {billed_txt}; shortfall {_money(-row['delta'])} {ccy}."
        if unbilled:
            calc += f" Entitlements not named on the invoice: {', '.join(unbilled)}."
            new_total = round(plan["total_value"] + row["delta"] * summary["periods_per_year"], 2)
            finding["alternative_action"] = {
                "type": "plan_amendment",
                "plan_id": plan["plan_id"],
                "change_set": {"total_value": new_total},
                "reason": f"If the customer no longer receives {', '.join(unbilled)}, lower the plan to "
                f"{_money(new_total)} {ccy} instead of invoicing the shortfall",
            }
        finding.update(
            type="underbilled",
            status="open",
            calculation=calc,
            unbilled_entitlements=unbilled,
            suggested_action={**make_good, "reason": f"Underbilled {_money(-row['delta'])} {ccy} for period {row['period_start']} → {row['period_end']}"},
        )
    elif row["status"] == "overbilled":
        finding.update(
            type="overbilled",
            status="open",
            calculation=f"{expected_txt}; {billed_txt}; excess {_money(row['delta'])} {ccy}.",
            suggested_action={
                "type": "credit_memo",
                "invoice_id": row["invoice_ids"][-1],
                "amount": row["delta"],
                "currency": ccy,
                "reason": f"Overbilled {_money(row['delta'])} {ccy} for period {row['period_start']} → {row['period_end']}",
            },
        )
    elif row["status"] == "corrected":
        finding.update(
            type="corrected",
            status="resolved",
            calculation=f"{expected_txt}; {billed_txt}; matches the plan, already corrected, no action needed.",
        )
    else:
        return None
    return finding


def reconcile_plan(plan_id: str, as_of=None) -> dict:
    """Full reconciliation of one plan: summary, period table, findings, totals, assumptions."""
    as_of = _date(as_of) if as_of else config.AS_OF_DATE
    plans = data.get_plans()
    plan = next((p for p in plans if p["plan_id"] == plan_id), None)
    if plan is None:
        raise ValueError(f"Unknown plan {plan_id}. Known plans: {', '.join(p['plan_id'] for p in plans)}")

    invoices = sorted((i for i in data.get_invoices() if i["plan_id"] == plan_id), key=lambda i: i["issue_date"])
    window, periods, dropped = build_schedule(plan, plans, as_of)
    unmatched = _match_invoices(periods, invoices)
    rows = [_evaluate_period(plan, p, data.get_credit_memos(), as_of) for p in periods]
    summary = _plan_summary(plan, window)

    findings = []
    for row in rows:
        before = [i for i in invoices if i["issue_date"] < row["period_start"]]
        after = [i for i in invoices if i["issue_date"] >= row["period_end"]]
        neighbours = []
        if before:
            neighbours.append(f"Previous invoice: {before[-1]['invoice_id']} issued {before[-1]['issue_date']}")
        if after:
            neighbours.append(f"Next invoice: {after[0]['invoice_id']} issued {after[0]['issue_date']}")
        f = _finding(plan, summary, row, as_of, neighbours)
        if f:
            findings.append(f)
    for inv in unmatched:
        findings.append({
            "finding_id": f"F-UNMATCHED-{inv['invoice_id']}",
            "plan_id": plan_id,
            "customer": plan["customer_name"],
            "type": "unmatched_invoice",
            "status": "needs_review",
            "evidence": [f"{inv['invoice_id']}: {_money(inv['amount_invoiced'])} {inv['currency']} issued {inv['issue_date']}"],
            "calculation": f"Invoice date falls outside every billing period of {plan_id} up to {as_of.isoformat()}.",
            "suggested_action": None,
        })

    assumptions = [
        f"{TERM_MONTHS}-month term; expected per period = total ÷ {summary['periods_per_year']}.",
        f"A period counts as missing once it ended more than {GRACE_DAYS} days before as-of {as_of.isoformat()}.",
    ]
    for start, end in dropped:
        assumptions.append(
            f"Partial period {start.isoformat()} → {end.isoformat()} not billed separately: "
            f"treated as covered by {window['superseded_by']}."
        )
    for row in rows:
        if row["status"] == "upcoming":
            assumptions.append(f"Period {row['period_start']} → {row['period_end']} not yet due.")

    open_f = [f for f in findings if f["status"] == "open"]
    totals = {
        "expected_due": round(sum(r["expected"] for r in rows if r["status"] != "upcoming"), 2),
        "billed": round(sum(r["billed"] for r in rows), 2),
        "credited": round(sum(r["credited"] for r in rows), 2),
        "net": round(sum(r["net"] for r in rows), 2),
        "open_underbilled": round(sum(-f["delta"] for f in open_f if f["delta"] < 0), 2),
        "open_overbilled": round(sum(f["delta"] for f in open_f if f["delta"] > 0), 2),
        "currency": plan["currency"],
    }
    return {
        "as_of": as_of.isoformat(),
        "plan": summary,
        "periods": rows,
        "findings": findings,
        "totals": totals,
        "assumptions": assumptions,
    }


def find_orphans(as_of=None) -> list[dict]:
    """Invoices with no plan_id, with a candidate plan matched by customer and date."""
    as_of = _date(as_of) if as_of else config.AS_OF_DATE
    plans = data.get_plans()
    findings = []
    for inv in data.get_invoices():
        if inv.get("plan_id"):
            continue
        issued = _date(inv["issue_date"])
        candidates = []
        for p in plans:
            w = plan_window(p, plans)
            if p["customer_name"] == inv["customer_name"] and w["start"] <= issued < w["end"]:
                candidates.append(f"{p['plan_id']} ({w['start'].isoformat()} → {w['end'].isoformat()})")
        calc = f"No plan_id. Customer {inv['customer_name']} and issue date {inv['issue_date']} "
        calc += f"fall within {', '.join(candidates)}." if candidates else "match no plan window."
        if issued > as_of:
            calc += f" Issued after as-of {as_of.isoformat()}."
        findings.append({
            "finding_id": f"F-ORPHAN-{inv['invoice_id']}",
            "plan_id": None,
            "customer": inv["customer_name"],
            "type": "orphan_invoice",
            "status": "needs_review",
            "amount": inv["amount_invoiced"],
            "currency": inv["currency"],
            "candidate_plans": [c.split(" ")[0] for c in candidates],
            "evidence": [
                f"{inv['invoice_id']}: {_money(inv['amount_invoiced'])} {inv['currency']} issued "
                f"{inv['issue_date']}, {inv['status']}, \"{inv['description']}\""
            ],
            "calculation": calc,
            "suggested_action": None,
        })
    return findings


def scan_all(as_of=None) -> dict:
    """Reconcile every plan plus orphan invoices, with portfolio totals."""
    as_of = _date(as_of) if as_of else config.AS_OF_DATE
    plans, findings = [], []
    for p in data.get_plans():
        result = reconcile_plan(p["plan_id"], as_of)
        plans.append({"plan_id": p["plan_id"], "customer": p["customer_name"], **result["totals"]})
        findings += result["findings"]
    findings += find_orphans(as_of)

    open_f = [f for f in findings if f["status"] == "open"]
    by_status = {}
    for f in findings:
        by_status[f["status"]] = by_status.get(f["status"], 0) + 1
    return {
        "as_of": as_of.isoformat(),
        "plans": plans,
        "findings": findings,
        "summary": {
            "findings_by_status": by_status,
            "open_underbilled": round(sum(-f["delta"] for f in open_f if f["delta"] < 0), 2),
            "open_overbilled": round(sum(f["delta"] for f in open_f if f["delta"] > 0), 2),
            "currency": "USD",
        },
    }
