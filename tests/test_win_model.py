import numpy as np
import pandas as pd
import pytest

from models.training.dataset_trainer import (
    Dataset, describe_fields, evaluate, fit, range_names, save, split, train,
)
from models.training.train_win_model import COLUMNS, FIELDS, FOLDER, LEFT_OUT
from models.win_model import WinModel, to_number

FACTS = {
    "product": "Exterior Accessories",
    "region": "Midwest",
    "channel": "Reseller",
    "competitor": "None",
    "amount": 25000,
    "past_purchases": "None",
}


@pytest.fixture(scope="module")
def model():
    return WinModel.load(FOLDER)


@pytest.fixture(scope="module")
def shown():
    return pd.read_csv(FOLDER / "deals.csv", keep_default_na=False)


def explain(model, **changes):
    return model.explain(pd.DataFrame([FACTS | changes]))[0]


def test_saved_scores_come_from_the_saved_model(model, shown):
    np.testing.assert_allclose(model.predict(shown), shown.win_chance, atol=1e-4)


def test_model_uses_nothing_learned_after_the_deal_moved(model):
    assert [f["key"] for f in model.fields] == [f["key"] for f in FIELDS]
    assert not set(LEFT_OUT) & set(COLUMNS)


def test_model_beats_the_simple_methods(model):
    metrics = model.details["metrics"]
    for simple in ("strongest_alone", "average_only"):
        assert metrics["model"]["brier"] < metrics[simple]["brier"]
        assert metrics["model"]["auc"] > metrics[simple]["auc"]
    assert metrics["test_deals"] == model.details["deals"]["test"]


def test_shown_deals_agree_with_the_reported_results(model, shown):
    """The sample is random, so its win rate should sit close to the full test."""
    metrics = model.details["metrics"]
    assert shown.won.mean() == pytest.approx(metrics["test_win_rate"], abs=0.03)
    top = shown.nlargest(200, "win_chance")
    assert top.won.mean() == pytest.approx(metrics["model"]["top_tenth_win_rate"], abs=0.1)


def test_reasons_point_the_right_way(model):
    chance, reasons = explain(model, past_purchases="Lowest band")
    assert chance > explain(model)[0]
    assert {r["feature"] for r in reasons} == set(FACTS)
    assert reasons[0]["feature"] == "past_purchases" and reasons[0]["points"] > 0
    sizes = [abs(r["points"]) for r in reasons]
    assert sizes == sorted(sizes, reverse=True)


def test_only_the_size_range_of_an_amount_counts(model):
    """Exact figures may have been filled in after a win, so the digits must not matter."""
    def chance(amount):
        return explain(model, amount=amount)[0]

    assert chance(25_000) == chance(31_847.12) == chance("$49,999")
    assert chance(25_000) != chance(250_000)
    assert {r["feature"]: r["value"] for r in explain(model)[1]}["amount"] == "$25,000 to $49,999"


@pytest.mark.parametrize("amount, name", [
    (0, "No amount"), (4_999, "Under $5,000"), (5_000, "$5,000 to $9,999"),
    (499_999, "$250,000 to $499,999"), (500_000, "$500,000 or more"), (1e12, "$500,000 or more"),
])
def test_size_ranges(model, amount, name):
    assert {r["feature"]: r["value"] for r in explain(model, amount=amount)[1]}["amount"] == name


def test_unknown_and_blank_facts(model):
    chance, reasons = explain(model, region="Atlantis")
    assert 0 < chance < 1
    assert "Atlantis (new to the model)" in {r["value"] for r in reasons}
    # Every IBM deal had these two, so a blank one cannot be judged.
    gaps = model.cannot_judge(pd.DataFrame([
        FACTS, FACTS | {"region": None}, FACTS | {"amount": None, "past_purchases": ""},
    ]))
    assert gaps == [[], [], ["Deal size", "Past purchases"]]


@pytest.mark.parametrize("text, number", [
    ("$5,000", 5000), (" 5000.50 ", 5000.5), ("(200)", -200), ("€ 1 200", 1200), ("45%", 45),
    ("1e3", 1000), (7, 7),
])
def test_reads_numbers(text, number):
    assert to_number(text) == number


@pytest.mark.parametrize("text", ["", "n/a", "Q2", "Tier 1", "2024-01-02", None, float("inf")])
def test_refuses_what_is_not_a_number(text):
    assert np.isnan(to_number(text))


def test_ranges_for_new_data():
    values = pd.DataFrame({
        "amount": [0, 0, *range(1000, 90000, 100)], "rating": [1, 2, 3] * 297 + [1],
        "source": ["Web", "web ", "", "Fair"] * 223,
    })
    fields = [
        {"key": "amount", "label": "Deal size", "type": "number"},
        {"key": "rating", "label": "Rating", "type": "number"},
        {"key": "source", "label": "Source", "type": "choice"},
    ]
    amount, rating, source = describe_fields(fields, values, "EUR")
    assert amount["names"][0] == "No amount" and amount["names"][-1].startswith("€")
    assert len(amount["names"]) == len(amount["starts"]) + 1
    assert rating["names"] == ["1", "2", "3"]
    assert source["choices"] == ["Fair", "Web"] and source["blanks"] and not rating["blanks"]
    assert range_names([10, 20], None) == ["Under 10", "10 to 19", "20 or more"]


def test_training_finds_a_planted_signal_and_repeats_exactly(tmp_path):
    rng = np.random.default_rng(0)
    n = 4000
    deals = pd.DataFrame({
        "opportunity_id": [str(i) for i in range(n)],
        "product": rng.choice(["A", "B"], n),
        "region": rng.choice(["N", "S"], n),
        "amount": rng.integers(0, 100_000, n),
    })
    base = np.where(deals["product"] == "A", 0.75, 0.2) + np.where(deals.region == "N", 0.1, -0.1)
    deals["won"] = rng.random(n) < base
    first, calibrate, test = split(deals)
    assert len(first) + len(calibrate) + len(test) == n
    assert first.index.max() < calibrate.index.min() < test.index.min()

    fields = [
        {"key": "product", "label": "Product", "type": "choice"},
        {"key": "region", "label": "Region", "type": "choice"},
        {"key": "amount", "label": "Deal size", "type": "number"},
    ]
    result = train(Dataset("Test", "USD", deals, fields, ordered_by="number"))
    described = result.model.fields
    again = fit(first, calibrate, described)
    np.testing.assert_array_equal(result.model.predict(test), again.predict(test))
    metrics = evaluate(again, first, calibrate, test)
    assert result.useful and metrics["model"]["auc"] > 0.75 and metrics["strongest"] == "Product"
    assert metrics["without_strongest"]["auc"] < 0.65
    assert sum(t["deals"] for t in metrics["tenths"]) == len(test)

    save(result, tmp_path)
    np.testing.assert_allclose(WinModel.load(tmp_path).predict(test), again.predict(test))


def test_predict_endpoint(client):
    answer = client.post("/api/model/predict", json={"facts": FACTS}).json()
    assert 0 < answer["win_chance"] < 1 and len(answer["reasons"]) == len(FACTS)
    for bad in ({"amount": -1}, {"amount": "lots"}, {"amount": None}, {"colour": "red"}):
        response = client.post("/api/model/predict", json={"facts": FACTS | bad})
        assert response.status_code == 422, bad


def test_a_shown_deal_scores_the_same_on_its_own_page(client, shown):
    page = client.get(f"/api/deals/{shown.iloc[0].opportunity_id}").json()
    answer = client.post("/api/model/predict", json={"facts": page["facts"]}).json()
    assert answer["win_chance"] == pytest.approx(page["win_chance"], abs=1e-4)
    assert answer["reasons"] == page["reasons"]
