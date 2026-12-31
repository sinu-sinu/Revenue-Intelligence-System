import json
from datetime import datetime, timedelta

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import app
from api.routes import deals, forecast, health
from app.services.data_loader import DataLoader

SOURCE = "data/predictions/latest_predictions.csv"


def write(folder, frame, age_days=0, rows=None):
    path = folder / "latest_predictions.csv"
    frame.to_csv(path, index=False)
    (folder / "predictions_metadata.json").write_text(json.dumps({
        "generated_at": (datetime.now() - timedelta(days=age_days)).isoformat(),
        "n_predictions": len(frame) if rows is None else rows,
    }))
    return DataLoader(str(path))


@pytest.fixture
def frame():
    return pd.read_csv(SOURCE).head(5)


def test_states(tmp_path, frame):
    assert write(tmp_path, frame).status().state == "ok"
    assert write(tmp_path, frame, age_days=60).status().state == "stale"
    assert write(tmp_path, frame.head(0)).status().state == "empty"
    assert DataLoader(str(tmp_path / "nowhere.csv")).status().state == "missing"


@pytest.mark.parametrize(
    "damage, reason",
    [
        (lambda f: f.drop(columns="risk_score"), "missing columns risk_score"),
        (lambda f: pd.concat([f, f]), "repeated"),
        (lambda f: f.assign(win_probability=1.4), "outside 0 to 1"),
        (lambda f: f.assign(product_sales_price="n/a"), "product_sales_price"),
        (lambda f: f.assign(risk_drivers="[{"), "cannot be read"),
    ],
)
def test_malformed(tmp_path, frame, damage, reason):
    status = write(tmp_path, damage(frame)).status()
    assert status.state == "malformed"
    assert reason in status.message


def test_row_count_must_match_metadata(tmp_path, frame):
    assert write(tmp_path, frame, rows=99).status().state == "malformed"


def serve(monkeypatch, loader):
    for module in (deals, forecast, health):
        monkeypatch.setattr(module, "data_loader", loader)
    return TestClient(app)


def test_missing_data_is_not_an_empty_pipeline(tmp_path, frame, monkeypatch):
    client = serve(monkeypatch, DataLoader(str(tmp_path / "nowhere.csv")))
    assert client.get("/api/health").json()["demo_data"]["state"] == "missing"
    for response in (client.get("/api/deals"), client.post("/api/forecast", json={})):
        assert response.status_code == 503
        assert "was not found" in response.json()["detail"]

    client = serve(monkeypatch, write(tmp_path, frame.head(0)))
    assert client.get("/api/deals").json()["total"] == 0
    assert client.get("/api/deals/summary").status_code == 200


def test_pages_cover_every_deal_once():
    client = TestClient(app)
    seen, offset = [], 0
    while True:
        page = client.get(
            "/api/deals", params={"limit": 500, "offset": offset, "sort_by": "risk_category"}
        ).json()
        if not page["deals"]:
            break
        seen += [d["opportunity_id"] for d in page["deals"]]
        offset += 500
    assert len(seen) == len(set(seen)) == page["total"] == 1589
    assert page["list_value"] == 3892229


def test_filtered_total_differs_from_pipeline_total():
    client = TestClient(app)
    page = client.get("/api/deals", params={"risk_category": "Medium"}).json()
    summary = client.get("/api/deals/summary").json()
    assert page["total"] == 31 < summary["total_deals"]
    assert page["list_value"] < summary["total_list_value"] == 3892229
    assert client.get("/api/deals", params={"sort_by": "nope"}).status_code == 422
