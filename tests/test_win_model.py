import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import app
from models.training.train_win_model import COLUMNS, LEFT_OUT, evaluate, fit, split
from models.win_model import FEATURES, WinModel, size_range

DEAL = {
    "product": "Exterior Accessories",
    "region": "Midwest",
    "channel": "Reseller",
    "competitor": "None",
    "amount": 25000,
    "client_history_band": 0,
}


@pytest.fixture(scope="module")
def model():
    return WinModel.load()


@pytest.fixture(scope="module")
def shown():
    return pd.read_csv("data/predictions/latest_predictions.csv", keep_default_na=False)


def test_saved_scores_come_from_the_saved_model(model, shown):
    np.testing.assert_allclose(model.predict(shown), shown.win_chance, atol=1e-4)


def test_model_uses_nothing_learned_after_the_deal_moved(model):
    assert model.booster.feature_name() == FEATURES
    assert not set(LEFT_OUT) & set(COLUMNS)
    assert "won" not in FEATURES


def test_model_beats_the_simple_methods(model):
    metrics = model.details["metrics"]
    for baseline in metrics["baselines"].values():
        assert metrics["model"]["brier"] < baseline["brier"]
        assert metrics["model"]["auc"] > baseline["auc"]
    assert metrics["test_deals"] == model.details["deals"]["test"]


def test_shown_deals_agree_with_the_reported_results(model, shown):
    """The sample is random, so its win rate should sit close to the full test."""
    assert shown.won.mean() == pytest.approx(model.details["metrics"]["test_win_rate"], abs=0.03)
    top = shown.nlargest(200, "win_chance")
    assert top.won.mean() == pytest.approx(
        model.details["metrics"]["model"]["top_tenth_win_rate"], abs=0.1
    )


def test_reasons_point_the_right_way(model):
    chance, reasons = model.explain(DEAL | {"client_history_band": 1})
    baseline, _ = model.explain(DEAL)
    assert chance > baseline
    assert {r["feature"] for r in reasons} == set(FEATURES)
    assert reasons[0]["feature"] == "client_history_band" and reasons[0]["points"] > 0
    sizes = [abs(r["points"]) for r in reasons]
    assert sizes == sorted(sizes, reverse=True)


def test_only_the_size_range_of_an_amount_counts(model):
    """Exact figures may have been filled in after a win, so the digits must not matter."""
    def chance(amount):
        return model.explain(DEAL | {"amount": amount})[0]

    assert chance(25_000) == chance(31_847.12) == chance(49_999)
    assert chance(25_000) != chance(250_000)
    reasons = {r["feature"]: r["value"] for r in model.explain(DEAL)[1]}
    assert reasons["amount"] == "$25,000 to $49,999"


@pytest.mark.parametrize("amount, name", [
    (0, "No amount"), (4_999, "Under $5,000"), (5_000, "$5,000 to $9,999"),
    (499_999, "$250,000 to $499,999"), (500_000, "$500,000 or more"), (1e12, "$500,000 or more"),
])
def test_size_ranges(amount, name):
    assert size_range(amount) == name


def test_an_unseen_category_is_treated_as_missing(model):
    assert 0 < model.predict(pd.DataFrame([DEAL | {"region": "Atlantis"}]))[0] < 1


def test_training_finds_a_planted_signal_and_repeats_exactly(tmp_path):
    rng = np.random.default_rng(0)
    n = 4000
    deals = pd.DataFrame({
        "product": rng.choice(["A", "B"], n),
        "region": rng.choice(["N", "S"], n),
        "channel": "Reseller",
        "competitor": rng.choice(["None", "Known"], n),
        "amount": rng.integers(0, 100_000, n),
        "client_history_band": rng.integers(0, 5, n),
    })
    deals["won"] = rng.random(n) < np.where(deals["product"] == "A", 0.8, 0.1)
    train, calibrate, test = split(deals)
    assert len(train) + len(calibrate) + len(test) == n
    assert train.index.max() < calibrate.index.min() < test.index.min()

    first, second = fit(train, calibrate), fit(train, calibrate)
    np.testing.assert_array_equal(first.predict(test), second.predict(test))
    metrics = evaluate(first, train, calibrate, test)
    assert metrics["model"]["auc"] > 0.8
    assert sum(t["deals"] for t in metrics["tenths"]) == len(test)

    first.save(tmp_path)
    np.testing.assert_allclose(WinModel.load(tmp_path).predict(test), first.predict(test))


def test_predict_endpoint():
    client = TestClient(app)
    answer = client.post("/api/model/predict", json=DEAL).json()
    assert 0 < answer["win_chance"] < 1
    assert len(answer["reasons"]) == len(FEATURES)

    unknown = client.post("/api/model/predict", json=DEAL | {"region": "Atlantis"})
    assert unknown.status_code == 422 and "Atlantis" in unknown.json()["detail"]
    for bad in ({"amount": -1}, {"client_history_band": 9}, {"amount": None}):
        assert client.post("/api/model/predict", json=DEAL | bad).status_code == 422


def test_a_shown_deal_scores_the_same_on_its_own_page(shown):
    client = TestClient(app)
    row = shown.iloc[0]
    page = client.get(f"/api/deals/{row.opportunity_id}").json()
    facts = {name: page[name] for name in FEATURES}
    answer = client.post("/api/model/predict", json=facts).json()
    assert answer["win_chance"] == pytest.approx(page["win_chance"], abs=1e-4)
    assert answer["reasons"] == page["reasons"]
