import random
from datetime import date
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

from api.main import app
from api.routes import changes as changes_route
from core.changes.report import ExportError, Period, build_report, parse_export, quarter_of
from core.changes.store import SnapshotStore

HEADER = "opportunity_id,as_of,currency,amount,owner,stage,projected_close,outcome"
MARCH = Period(date(2026, 3, 1), date(2026, 3, 31))


def export(as_of, *rows):
    """Each row is (id, amount, projected_close, outcome[, currency])."""
    lines = [HEADER]
    for deal_id, amount, close, outcome, *rest in rows:
        currency = rest[0] if rest else "USD"
        lines.append(f"{deal_id},{as_of},{currency},{amount},Ana,Proposal,{close},{outcome}")
    return "\n".join(lines)


def compare(before, after, period=MARCH):
    reports = build_report(
        parse_export(export("2026-03-20", *before)),
        parse_export(export("2026-03-27", *after)),
        period,
    )
    return {r.currency: r for r in reports}


def test_push_out_of_period_from_the_plan():
    report = compare(
        [("A", 40000, "2026-03-28", "open")], [("A", 40000, "2026-04-12", "open")]
    )["USD"]
    [change] = report.review
    assert (report.opening, report.closing) == (40000, 0)
    assert [(e.category, e.amount) for e in change.effects] == [("pushed", -40000)]
    assert change.evidence == ["Projected close: 2026-03-28 to 2026-04-12 (15 days later)"]
    assert change.question == "Who confirmed the revised date?"


@pytest.mark.parametrize(
    "before, after, expected",
    [
        (None, (100, "2026-03-30", "open"), [("added", 100)]),
        (None, (100, "2026-04-30", "open"), [("added", 0)]),
        (None, (100, "2026-03-25", "won"), [("won", 0)]),
        ((100, "2026-03-30", "open"), None, [("missing", -100)]),
        ((100, "2026-03-20", "won"), None, []),
        ((100, "2026-03-30", "open"), (120, "2026-03-26", "won"), [("won", -100)]),
        ((100, "2026-03-30", "open"), (100, "2026-03-30", "lost"), [("lost", -100)]),
        ((100, "2026-03-30", "lost"), (100, "2026-03-30", "open"), [("outcome_changed", 100)]),
        ((100, "2026-04-30", "open"), (100, "2026-03-30", "open"), [("pulled_in", 100)]),
        ((100, "2026-02-27", "open"), (100, "2026-03-30", "open"), [("pushed", 100)]),
        ((100, "2026-03-25", "open"), (100, "2026-03-30", "open"), [("pushed", 0)]),
        ((100, "2026-03-30", "open"), (60, "2026-03-30", "open"), [("resized", -40)]),
        ((100, "2026-04-30", "open"), (60, "2026-03-30", "open"),
         [("pulled_in", 100), ("resized", -40)]),
        ((100, "2026-03-30", "open"), (60, "2026-04-30", "open"),
         [("pushed", -100), ("resized", 0)]),
        ((100, "2026-03-30", "open"), (100, "", "open"), [("unexplained", -100)]),
        ((100, "2026-03-30", "open"), ("", "2026-03-30", "open"), [("unexplained", -100)]),
        ((100, "2026-03-30", "open"), (100, "2026-03-30", "open"), []),
    ],
)
def test_classification(before, after, expected):
    anchor = ("Z", 1, "2026-03-30", "open")
    report = compare(
        [("A", *before), anchor] if before else [anchor],
        [("A", *after), anchor] if after else [anchor],
    )["USD"]
    effects = [(e.category, e.amount) for c in report.changes for e in c.effects]
    assert effects == expected
    assert report.unreconciled == 0


def test_every_currency_reconciles_on_random_exports():
    rng = random.Random(1)

    def rows():
        return [
            (
                f"D{i}",
                rng.choice(["", "0", "19.99", "0.1", "0.2", "1000", "250000.01"]),
                rng.choice(["", "2026-02-10", "2026-03-01", "2026-03-31", "2026-04-01"]),
                rng.choice(["open", "open", "open", "won", "lost"]),
                rng.choice(["USD", "USD", "EUR"]),
            )
            for i in range(60)
            if rng.random() < 0.8
        ]

    for _ in range(200):
        before, after = rows(), rows()
        reports = compare(before, after)
        for currency, report in reports.items():
            def total(side):
                return sum(
                    Decimal(a or 0) for _, a, close, outcome, c in side
                    if c == currency and outcome == "open" and "2026-03-01" <= close <= "2026-03-31"
                )

            assert report.opening == total(before)
            assert report.closing == total(after)
            assert report.unreconciled == 0


def test_currencies_are_never_combined():
    reports = compare(
        [("A", 100, "2026-03-30", "open", "USD"), ("B", 50, "2026-03-30", "open", "EUR")],
        [("A", 90, "2026-03-30", "open", "EUR"), ("B", 50, "2026-03-30", "open", "EUR")],
    )
    assert (reports["USD"].opening, reports["USD"].closing) == (100, 0)
    assert (reports["EUR"].opening, reports["EUR"].closing) == (50, 140)
    assert reports["EUR"].review[0].question == "Which currency is correct?"


def test_review_ranks_by_effect_and_leaves_out_wins():
    report = compare(
        [("BIG", 900, "2026-06-30", "open"), ("WON", 500, "2026-03-30", "open"),
         ("PUSH", 300, "2026-03-30", "open"), ("CUT", 200, "2026-03-30", "open")],
        [("BIG", 950, "2026-06-30", "open"), ("WON", 500, "2026-03-30", "won"),
         ("PUSH", 300, "2026-04-30", "open"), ("CUT", 150, "2026-03-30", "open")],
    )["USD"]
    assert [c.deal.opportunity_id for c in report.review] == ["PUSH", "CUT"]
    assert [c.deal.opportunity_id for c in report.largest] == ["BIG", "PUSH", "CUT"]


def test_export_order_must_be_forward():
    export_a = parse_export(export("2026-03-20", ("A", 1, "2026-03-30", "open")))
    with pytest.raises(ValueError, match="later as_of"):
        build_report(export_a, export_a, MARCH)


def test_quarters():
    assert quarter_of(date(2026, 12, 31)) == Period(date(2026, 10, 1), date(2026, 12, 31))
    assert quarter_of(date(2024, 2, 29)) == Period(date(2024, 1, 1), date(2024, 3, 31))


@pytest.mark.parametrize(
    "text, problem",
    [
        ("", "Missing columns"),
        ("opportunity_id,amount\nA,1", "Missing columns: as_of"),
        (HEADER, "no deals"),
        (export("2026-03-20", ("A", 1, "2026-03-30", "open"), ("A", 2, "2026-03-30", "open")),
         "more than once"),
        (export("20 March", ("A", 1, "2026-03-30", "open")), "as_of '20 March'"),
        (export("2026-03-20", ("A", "$1", "2026-03-30", "open")), "amount '$1'"),
        (export("2026-03-20", ("A", "NaN", "2026-03-30", "open")), "amount 'NaN'"),
        (export("2026-03-20", ("A", "-5", "2026-03-30", "open")), "amount '-5'"),
        (export("2026-03-20", ("A", 1, "30/03/2026", "open")), "projected_close '30/03/2026'"),
        (export("2026-03-20", ("A", 1, "2026-03-30", "Negotiating")), "outcome 'Negotiating'"),
        (export("2026-03-20", ("A", 1, "2026-03-30", "open", "Dollars")), "currency 'Dollars'"),
        (HEADER + "\nA,2026-03-20,USD", "Row 2: the number of fields"),
        (export("2026-03-20", ("A", 1, "2026-03-30", "open")) + "\n"
         + export("2026-03-21", ("B", 1, "2026-03-30", "open")).splitlines()[1],
         "same on every row"),
    ],
)
def test_bad_exports_are_refused_with_a_reason(text, problem):
    with pytest.raises(ExportError) as error:
        parse_export(text)
    assert problem in str(error.value)


@pytest.fixture
def client(tmp_path, monkeypatch):
    samples = changes_route.store.sample_folder
    monkeypatch.setattr(changes_route, "store", SnapshotStore(tmp_path / "s", samples))
    return TestClient(app)


def send(client, text, content_type="text/csv"):
    return client.post("/api/snapshots", content=text, headers={"Content-Type": content_type})


def test_import_is_idempotent_and_replaces_samples(client):
    assert [s["sample"] for s in client.get("/api/snapshots").json()] == [True, True]

    text = export("2026-03-20", ("A", 100, "2026-03-30", "open"))
    first, again = send(client, text), send(client, "\ufeff" + text.replace("\n", "\r\n"))
    assert (first.status_code, again.status_code) == (201, 200)
    assert first.json()["snapshot"]["id"] == again.json()["snapshot"]["id"]
    assert [s["sample"] for s in client.get("/api/snapshots").json()] == [False]
    assert client.get("/api/changes").status_code == 404

    send(client, export("2026-03-27", ("A", 100, "2026-04-02", "open")))
    report = client.get("/api/changes").json()
    assert (report["period_start"], report["period_end"]) == ("2026-01-01", "2026-03-31")
    [usd] = report["currencies"]
    assert (usd["opening"], usd["closing"], usd["reconciled"]) == (100, 0, True)


def test_two_exports_with_the_same_time_need_an_earlier_one(client):
    send(client, export("2026-03-20", ("A", 100, "2026-03-30", "open")))
    send(client, export("2026-03-20", ("A", 200, "2026-03-30", "open")))
    response = client.get("/api/changes")
    assert response.status_code == 404
    assert "earlier as-of" in response.json()["detail"]


def test_import_errors(client):
    assert send(client, "a,b\n1,2").json()["detail"]["problems"]
    assert send(client, "a,b\n1,2").status_code == 422
    assert send(client, b"\xff\xfe\x00").status_code == 422
    # text/plain would skip the browser's cross-origin preflight
    assert send(client, "a,b", "text/plain").status_code == 415
    assert client.get("/api/changes?earlier=../x&later=../y").status_code == 404


def test_sample_report_and_verdicts(client):
    report = client.get("/api/changes").json()
    assert report["earlier"]["sample"]
    assert [c["currency"] for c in report["currencies"]] == ["EUR", "USD"]
    assert all(c["reconciled"] for c in report["currencies"])

    pair = {"earlier": report["earlier"]["id"], "later": report["later"]["id"]}
    verdict = {**pair, "opportunity_id": "OPP-1001", "worth_discussing": True}
    assert client.put("/api/changes/verdict", json=verdict).json() == {"OPP-1001": True}
    assert client.get("/api/changes").json()["verdicts"] == {"OPP-1001": True}
    verdict["worth_discussing"] = None
    assert client.put("/api/changes/verdict", json=verdict).json() == {}
    assert client.put(
        "/api/changes/verdict", json={**verdict, "opportunity_id": "nope"}
    ).status_code == 404


def test_period_bounds_must_be_complete_and_ordered(client):
    assert client.get("/api/changes?start=2026-03-01").status_code == 422
    assert client.get("/api/changes?start=2026-03-31&end=2026-03-01").status_code == 422
