import shutil

import pandas as pd
import pytest

from app.services.data_loader import DataLoader
from app.services.dataset_store import DatasetStore
from models.training.train_win_model import FOLDER


@pytest.fixture
def folder(tmp_path):
    shutil.copytree(FOLDER, tmp_path / "ds")
    return tmp_path / "ds"


def change(folder, edit):
    frame = pd.read_csv(folder / "deals.csv", keep_default_na=False).head(5)
    edit(frame).to_csv(folder / "deals.csv", index=False)
    return DataLoader(folder).status()


def test_states(folder, tmp_path):
    assert DataLoader(FOLDER).status().state == "ok"
    assert change(folder, lambda f: f.head(0)).state == "empty"
    (folder / "model.txt").unlink()
    status = DataLoader(folder).status()
    assert status.state == "missing" and "model.txt" in status.message
    assert DataLoader(tmp_path / "nowhere").status().state == "missing"


@pytest.mark.parametrize(
    "damage, reason",
    [
        (lambda f: f.drop(columns="region"), "missing columns region"),
        (lambda f: pd.concat([f, f]), "repeated"),
        (lambda f: f.assign(win_chance=1.4), "outside 0 to 1"),
        (lambda f: f.assign(amount="lots"), "amount"),
        (lambda f: f.assign(won="maybe"), "won has values"),
        (lambda f: f.assign(win_chance=0.5), "different model"),
    ],
)
def test_malformed(folder, damage, reason):
    status = change(folder, damage)
    assert status.state == "malformed"
    assert reason in status.message


def test_damaged_model_is_reported(folder):
    (folder / "model.json").write_text("{")
    assert DataLoader(folder).status().state == "malformed"


def test_missing_data_is_not_an_empty_pipeline(client, tmp_path, monkeypatch):
    import api.routes as routes

    broken = DatasetStore(tmp_path / "none", tmp_path / "nowhere")
    for module in (routes.changes, routes.deals, routes.health, routes.model):
        monkeypatch.setattr(module, "datasets", broken)
    assert client.get("/api/health").json()["win_model"]["state"] == "missing"
    for path in ("/api/deals", "/api/model"):
        response = client.get(path)
        assert response.status_code == 503
        assert "train_win_model" in response.json()["detail"]
    # The weekly report still works, and says why it has no chances.
    usd = client.get("/api/changes").json()["currencies"][-1]
    assert usd["changes"] and "was not found" in usd["no_chances"]


def test_pages_cover_every_deal_once(client):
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


def test_filters_and_totals(client):
    everything = client.get("/api/deals").json()
    page = client.get("/api/deals", params={"won": False, "min_chance": 50, "limit": 500}).json()
    assert 0 < page["total"] == len(page["deals"]) < everything["total"]
    assert min(d["win_chance"] for d in page["deals"]) >= 0.5
    assert page["actual_wins"] == 0 and not any(d["won"] for d in page["deals"])
    assert client.get("/api/deals", params={"sort_by": "nope"}).status_code == 422
    assert client.get("/api/deals/nope").status_code == 404
