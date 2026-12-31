"""Learning from a company's own closed deals."""

import numpy as np
import pandas as pd
import pytest

from models.training.dataset_trainer import TrainingError
from models.training.deal_file import inspect, read_dates, read_table
from tests.conftest import crm_file


def upload(client, frame, **csv):
    text = frame if isinstance(frame, str) else frame.to_csv(index=False, **csv)
    return client.post(
        "/api/datasets/inspect", content=text.encode(), headers={"Content-Type": "text/csv"}
    )


def learn(client, frame, **changes):
    seen = upload(client, frame).json()
    body = {"draft": seen["draft"], "name": "Our deals", **seen["guess"], **changes}
    return client.post("/api/datasets", json=body)


def test_guesses_the_columns(client):
    seen = upload(client, crm_file()).json()
    assert seen["guess"] == {
        "result": "Status", "won": ["Closed Won"], "lost": ["Closed Lost"],
        "amount": "Deal Value", "created": "Create Date", "deal_id": "Deal ID",
        "facts": ["Lead Source", "Employees"],
    }
    columns = {c["name"]: c for c in seen["columns"]}
    assert "later" in columns["Loss Reason"]["why_not"]
    assert columns["Create Date"]["day_first"] is True


def test_learns_and_switches(client, store):
    answer = learn(client, crm_file()).json()
    assert answer["status"] == "ready" and answer["skipped"]["open"] > 200
    assert answer["metrics"]["strongest"] == "Lead Source"

    ibm, mine = client.get("/api/datasets").json()
    assert ibm["sample"] and not ibm["active"]
    assert mine["active"] and mine["name"] == "Our deals" and mine["id"] == answer["id"]
    report = client.get("/api/model").json()
    assert [f["label"] for f in report["fields"]] == ["Deal size", "Lead Source", "Employees"]
    assert report["ordered_by"] == "created date" and "Loss Reason" in report["left_out"]

    facts = {"amount": 20000, "employees": 3000}
    ask = lambda source: client.post(  # noqa: E731
        "/api/model/predict", json={"facts": facts | {"lead_source": source}}
    ).json()["win_chance"]
    assert ask("Referral") > ask("Website") + 0.2
    deal = client.get("/api/deals").json()["deals"][0]
    assert client.get(f"/api/deals/{deal['opportunity_id']}").json()["facts"] == deal["facts"]
    # The upload itself is not kept, only the scored test deals.
    assert not list(store.folder.rglob("drafts/*"))


def test_waits_for_a_locked_file(client, monkeypatch):
    """Windows can hold a new file for a moment while it is scanned."""
    import app.services.dataset_store as module

    real, refused = module.os.replace, []

    def busy(source, target):
        if len(refused) < 2:
            refused.append(source)
            raise PermissionError
        return real(source, target)

    monkeypatch.setattr(module.os, "replace", busy)
    assert learn(client, crm_file()).json()["status"] == "ready" and len(refused) == 2


def test_newest_deals_are_the_test(client, store):
    frame = crm_file().sample(frac=1, random_state=1)
    learn(client, frame)
    assert store.current().status().state == "ok"
    shown = store.current().deals.opportunity_id
    assert shown.min() > "D/02000"  # IDs follow the created date


def test_switch_rename_and_delete(client, store):
    mine = learn(client, crm_file()).json()["id"]
    client.put("/api/datasets/active", json={"id": "ibm"})
    assert client.get("/api/model").json()["name"] == "IBM sample deals"
    client.put("/api/datasets/active", json={"id": mine})
    renamed = client.patch(f"/api/datasets/{mine}", json={"name": "North team"}).json()
    assert renamed[1]["name"] == client.get("/api/model").json()["name"] == "North team"
    left = client.delete(f"/api/datasets/{mine}").json()
    assert [d["id"] for d in left] == ["ibm"] and left[0]["active"]
    assert not (store.folder / mine).exists()

    assert client.delete("/api/datasets/ibm").status_code == 422
    assert client.patch("/api/datasets/ibm", json={"name": "x"}).status_code == 422
    for bad in ("nope", "..", "20260101000000-abcdef"):
        assert client.put("/api/datasets/active", json={"id": bad}).status_code == 404
    assert store.sample_folder.exists()


def test_stops_at_a_fact_that_gives_the_result_away(client):
    facts = ["Lead Source", "Employees", "Loss Reason"]
    answer = learn(client, crm_file(), facts=facts).json()
    assert answer["status"] == "review"
    assert [s["label"] for s in answer["suspects"]] == ["Loss Reason"]
    assert client.get("/api/datasets").json()[0]["active"]
    kept = learn(client, crm_file(), facts=facts, keep=["Loss Reason"]).json()
    assert kept["status"] == "ready"


def test_a_model_that_only_guesses_is_not_used(client):
    for seed in range(4):
        answer = learn(client, crm_file(1500, seed, signal=False)).json()
        assert answer["status"] == "no_signal"
    assert [d["id"] for d in client.get("/api/datasets").json()] == ["ibm"]


def test_works_without_dates_amounts_or_ids(client):
    frame = crm_file()[["Lead Source", "Employees", "Status"]]
    assert learn(client, frame).json()["status"] == "ready"
    assert client.get("/api/model").json()["ordered_by"] is None


@pytest.mark.parametrize("change, reason", [
    ({"won": []}, "at least one value for won"),
    ({"won": ["Closed Won"], "lost": ["Closed Won"]}, "different one for lost"),
    ({"facts": [], "amount": None}, "at least one fact"),
    ({"facts": ["Shoe size"]}, "no column named Shoe size"),
    ({"amount": "Lead Source"}, "not numbers"),
    ({"created": "Lead Source"}, "cannot read"),
])
def test_explains_a_bad_choice(client, change, reason):
    response = learn(client, crm_file(), **change)
    assert response.status_code == 422 and reason in response.json()["detail"]


def test_asks_about_dates_that_read_both_ways(client):
    frame = crm_file()
    frame["Create Date"] = "03/04/2026"
    response = learn(client, frame)
    assert response.status_code == 422 and "day or the month" in response.json()["detail"]
    assert learn(client, frame, day_first=True).status_code == 200


def test_needs_enough_deals(client):
    response = learn(client, crm_file(300))
    assert response.status_code == 422 and "at least 400 closed deals" in response.json()["detail"]


@pytest.mark.parametrize("text, reason", [
    ("just one column\n1\n", "one column"),
    ("Name,name\na,b\n", "Two columns"),
    ("a,\n1,2\n", "no name"),
    ("a,b\n", "no deals"),
])
def test_explains_a_bad_file(client, text, reason):
    response = upload(client, text)
    assert response.status_code == 422 and reason in response.json()["detail"]


def test_reads_semicolons_and_decimal_commas(client):
    frame = crm_file()
    frame["Deal Value"] = np.random.default_rng(0).integers(1000, 90000, len(frame))
    frame["Deal Value"] = [f"{v:,}".replace(",", ".") + ",50" for v in frame["Deal Value"]]
    text = "\ufeff" + frame.to_csv(index=False, sep=";", lineterminator="\r\n")
    seen = upload(client, text).json()
    assert seen["guess"]["amount"] == "Deal Value"
    learn(client, text)
    amounts = [d["facts"]["amount"] for d in client.get("/api/deals").json()["deals"]]
    assert all(1000 <= a <= 90001 and a % 1 == 0.5 for a in amounts)


def test_dates():
    text = pd.Series(["2026-03-04", "2026-03-04T10:00:00Z", "4/3/2026", "31.12.2025", "soon", ""])
    days = read_dates(text, day_first=True)
    assert days.dt.strftime("%Y-%m-%d").tolist()[:4] == ["2026-03-04"] * 3 + ["2025-12-31"]
    assert days.isna().tolist() == [False] * 4 + [True] * 2
    table = read_table("When,Result\n" + "03/04/2026,won\n04/05/2026,lost\n")
    column = inspect(table)["columns"][0]
    assert column["ambiguous_dates"] and column["day_first"] is None


def test_old_uploads_are_cleared(client, store):
    upload(client, crm_file())
    upload(client, crm_file(seed=1))
    assert len(list((store.folder / "drafts").iterdir())) == 1
    client.delete("/api/datasets/draft")
    assert not (store.folder / "drafts").exists()
    with pytest.raises(KeyError):
        store._draft("../../../etc")


def test_too_many_choices_are_refused_not_trained():
    with pytest.raises(TrainingError):
        read_table(",".join(f"c{i}" for i in range(300)) + "\n" + ",".join("1" * 300) + "\n")


# Win chances in the weekly report

def export(rows, extra="", day="2026-03-27"):
    header = "opportunity_id,as_of,currency,amount,owner,stage,projected_close,outcome" + extra
    return "\n".join([header, *(r.replace("DAY", day) for r in rows)]) + "\n"


def weekly(client, rows, extra):
    for day in ("2026-03-20", "2026-03-27"):
        reply = client.post(
            "/api/snapshots", content=export(rows, extra, day), headers={"Content-Type": "text/csv"}
        )
        assert reply.status_code == 201, reply.json()
    return {c["currency"]: c for c in client.get("/api/changes").json()["currencies"]}


def test_sample_deals_have_chances(client):
    report = {c["currency"]: c for c in client.get("/api/changes").json()["currencies"]}
    deals = {d["opportunity_id"]: d for d in report["USD"]["changes"] + report["USD"]["largest"]}
    calder = deals["OPP-1003"]
    assert 0 < calder["win_chance"] < 1 and len(calder["reasons"]) == 6
    again = client.post("/api/model/predict", json={"facts": calder["facts"]}).json()
    assert again["win_chance"] == pytest.approx(calder["win_chance"])
    assert all(d["win_chance"] is None for d in deals.values() if not d["after"] or d["after"]["outcome"] != "open")
    assert "EUR" in report["EUR"]["no_chances"] and report["USD"]["no_chances"] is None
    assert all(d["win_chance"] is None for d in report["EUR"]["largest"])


def test_says_which_column_is_missing(client):
    report = weekly(client, ["A,DAY,USD,5000,Kim,New,2026-03-30,open,Midwest"], ",Region")
    assert "no column for Product, Sales channel, Competitor and Past purchases" in (
        report["USD"]["no_chances"]
    )
    assert report["USD"]["largest"][0]["win_chance"] is None


def test_own_model_scores_own_export(client):
    learn(client, crm_file())
    report = weekly(client, [
        "A,DAY,USD,5000,Kim,New,2026-03-30,open,Referral,3000",
        "B,DAY,USD,5000,Kim,New,2026-03-30,open,Website,20",
        "C,DAY,USD,5000,Kim,New,2026-03-30,open,Website,",
    ], ",lead_source,EMPLOYEES")
    deals = {d["opportunity_id"]: d for d in report["USD"]["largest"]}
    assert deals["A"]["win_chance"] > deals["B"]["win_chance"]
    assert deals["C"]["win_chance"] is None and deals["C"]["no_chance"].endswith("Employees is blank.")
