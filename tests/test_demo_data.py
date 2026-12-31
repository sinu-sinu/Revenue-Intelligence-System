import json
import shutil

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import app
from api.routes import deals, health, model
from app.services.data_loader import DataLoader
from models.win_model import ARTIFACTS

SOURCE = "data/predictions/latest_predictions.csv"
METADATA = "data/predictions/predictions_metadata.json"


def write(folder, frame, **metadata):
    path = folder / "latest_predictions.csv"
    frame.to_csv(path, index=False)
    details = json.loads(open(METADATA).read()) | {"n_predictions": len(frame)} | metadata
    (folder / "predictions_metadata.json").write_text(json.dumps(details))
    return DataLoader(str(path))


@pytest.fixture
def frame():
    return pd.read_csv(SOURCE, keep_default_na=False).head(5)


def test_states(tmp_path, frame):
    assert write(tmp_path, frame).status().state == "ok"
    assert write(tmp_path, frame.head(0)).status().state == "empty"
    assert DataLoader(str(tmp_path / "nowhere.csv")).status().state == "missing"
    no_model = DataLoader(SOURCE, artifacts=str(tmp_path)).status()
    assert no_model.state == "missing" and "train_win_model" in no_model.message


@pytest.mark.parametrize(
    "damage, reason",
    [
        (lambda f: f.drop(columns="region"), "missing columns region"),
        (lambda f: pd.concat([f, f]), "repeated"),
        (lambda f: f.assign(win_chance=1.4), "outside 0 to 1"),
        (lambda f: f.assign(amount="n/a"), "amount"),
        (lambda f: f.assign(won="maybe"), "won has values"),
    ],
)
def test_malformed(tmp_path, frame, damage, reason):
    status = write(tmp_path, damage(frame)).status()
    assert status.state == "malformed"
    assert reason in status.message


def test_metadata_must_match(tmp_path, frame):
    assert write(tmp_path, frame, n_predictions=99).status().state == "malformed"
    other = write(tmp_path, frame, generated_at="2020-01-01T00:00:00").status()
    assert other.state == "malformed" and "different model" in other.message


def test_damaged_model_is_reported(tmp_path):
    shutil.copytree(ARTIFACTS, tmp_path / "a")
    (tmp_path / "a" / "win_model.json").write_text("{")
    assert DataLoader(SOURCE, artifacts=str(tmp_path / "a")).status().state == "malformed"


def serve(monkeypatch, loader):
    for module in (deals, health, model):
        monkeypatch.setattr(module, "data_loader", loader)
    return TestClient(app)


def test_missing_data_is_not_an_empty_pipeline(tmp_path, frame, monkeypatch):
    client = serve(monkeypatch, DataLoader(str(tmp_path / "nowhere.csv")))
    assert client.get("/api/health").json()["win_model"]["state"] == "missing"
    for path in ("/api/deals", "/api/model", "/api/model/options"):
        response = client.get(path)
        assert response.status_code == 503
        assert "was not found" in response.json()["detail"]


def test_pages_cover_every_deal_once():
    client = TestClient(app)
    seen, offset = [], 0
    while True:
        page = client.get(
            "/api/deals", params={"limit": 500, "offset": offset, "sort_by": "region"}
        ).json()
        if not page["deals"]:
            break
        seen += [d["opportunity_id"] for d in page["deals"]]
        offset += 500
    assert len(seen) == len(set(seen)) == page["total"] == 2000


def test_filters_and_totals():
    client = TestClient(app)
    everything = client.get("/api/deals").json()
    page = client.get(
        "/api/deals",
        params={"region": ["Midwest", "Pacific"], "min_chance": 50, "limit": 500},
    ).json()
    assert 0 < page["total"] == len(page["deals"]) < everything["total"]
    assert {d["region"] for d in page["deals"]} == {"Midwest", "Pacific"}
    assert min(d["win_chance"] for d in page["deals"]) >= 0.5
    assert page["actual_wins"] == sum(d["won"] for d in page["deals"])
    assert client.get("/api/deals", params={"sort_by": "nope"}).status_code == 422
    assert client.get("/api/deals/nope").status_code == 404
