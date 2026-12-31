import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import api.routes.changes
import api.routes.datasets
import api.routes.deals
import api.routes.health
import api.routes.model
from api.main import app
from app.services.dataset_store import ROOT, DatasetStore
from core.changes.store import SnapshotStore


@pytest.fixture
def store(tmp_path, monkeypatch):
    """Datasets in a temporary folder, so tests never touch the ones on this computer."""
    fresh = DatasetStore(tmp_path / "datasets", ROOT / "models" / "datasets" / "ibm")
    for module in ("changes", "datasets", "deals", "health", "model"):
        monkeypatch.setattr(getattr(api.routes, module), "datasets", fresh)
    monkeypatch.setattr(
        api.routes.changes, "store",
        SnapshotStore(tmp_path / "snapshots", ROOT / "dataset" / "sample_exports"),
    )
    return fresh


@pytest.fixture
def client(store):
    return TestClient(app)


def crm_file(n=3000, seed=0, signal=True) -> pd.DataFrame:
    """A made-up CRM export whose columns share nothing with IBM's."""
    rng = np.random.default_rng(seed)
    created = pd.Timestamp("2023-01-01") + pd.to_timedelta(np.sort(rng.integers(0, 900, n)), "D")
    source = rng.choice(["Referral", "Website", "Trade show", ""], n, p=[0.3, 0.4, 0.25, 0.05])
    staff = rng.integers(5, 5000, n)
    chance = np.where(source == "Referral", 0.7, 0.25) + np.where(staff > 1000, 0.1, -0.1)
    won = rng.random(n) < (chance if signal else 0.4)
    status = np.where(won, "Closed Won", "Closed Lost")
    status[rng.random(n) < 0.1] = "Negotiation"
    return pd.DataFrame({
        "Deal ID": [f"D/{i:05d}" for i in range(n)],
        "Create Date": created.strftime("%d/%m/%Y"),
        "Lead Source": source,
        "Employees": staff,
        "Deal Value": [f"${v:,.2f}" for v in rng.integers(1000, 90000, n)],
        "Status": status,
        "Close Date": "01/02/2026",
        "Loss Reason": np.where(status == "Closed Lost", "Price", ""),
    })
