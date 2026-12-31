"""Chance that a sales opportunity is won, with the reasons behind each estimate.

A LightGBM model plus a calibration step that turns its score into a probability.
Every input is something a rep can know when the deal is opened. Train it with:

    python -m models.training.train_win_model
"""

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ARTIFACTS = Path("models/artifacts")

CATEGORICAL = ["product", "region", "channel", "competitor"]
NUMERIC = ["amount", "client_history_band"]
FEATURES = CATEGORICAL + NUMERIC

# The model sees only which range an amount falls in. In the training data, deals with an
# exact figure won far more often than round ones of the same size, probably because the
# figure was corrected after the win. The digits would give the result away.
SIZE_STARTS = [1, 5_000, 10_000, 25_000, 50_000, 100_000, 250_000, 500_000]

LABELS = {
    "product": "Product",
    "region": "Region",
    "channel": "Sales channel",
    "competitor": "Competitor",
    "amount": "Deal size",
    "client_history_band": "Past purchases",
}


def sigmoid(score):
    return 1 / (1 + np.exp(-np.asarray(score, dtype=float)))


def size_range(amount: float) -> str:
    """The range an amount falls in, such as "$25,000 to $49,999"."""
    i = int(np.digitize(amount, SIZE_STARTS))
    if i == 0:
        return "No amount"
    if i == 1:
        return f"Under ${SIZE_STARTS[1]:,}"
    if i == len(SIZE_STARTS):
        return f"${SIZE_STARTS[-1]:,} or more"
    return f"${SIZE_STARTS[i - 1]:,} to ${SIZE_STARTS[i] - 1:,}"


class WinModel:
    def __init__(self, booster: lgb.Booster, details: dict):
        self.booster = booster
        self.details = details  # categories, calibration, metrics and training facts

    @staticmethod
    def encode(deals: pd.DataFrame, categories: dict[str, list[str]]) -> np.ndarray:
        """Numbers for LightGBM. A category it was not trained on counts as missing."""
        columns = [
            deals[c].map({name: i for i, name in enumerate(categories[c])}).astype(float)
            for c in CATEGORICAL
        ]
        columns.append(np.digitize(deals["amount"].astype(float), SIZE_STARTS))
        columns.append(deals["client_history_band"].astype(float))
        return np.column_stack(columns)

    def _score(self, deals: pd.DataFrame) -> np.ndarray:
        raw = self.booster.predict(self.encode(deals, self.details["categories"]), raw_score=True)
        return self.details["slope"] * raw + self.details["intercept"]

    def predict(self, deals: pd.DataFrame) -> np.ndarray:
        """Chance of winning each deal, from 0 to 1."""
        return sigmoid(self._score(deals))

    def explain(self, deal: dict) -> tuple[float, list[dict]]:
        """The chance, and how many points each fact adds to it or takes away.

        A fact's points are the gap between the estimate and the same estimate without
        that fact's SHAP value. They show size and direction and do not sum to the chance.
        """
        frame = pd.DataFrame([deal])
        chance = float(self.predict(frame)[0])
        encoded = self.encode(frame, self.details["categories"])
        shap = self.booster.predict(encoded, pred_contrib=True)[0][:-1] * self.details["slope"]
        score = float(self._score(frame)[0])
        reasons = [
            {
                "feature": feature,
                "label": LABELS[feature],
                "value": size_range(deal[feature]) if feature == "amount" else deal[feature],
                "points": round(100 * (chance - float(sigmoid(score - value))), 1),
            }
            for feature, value in zip(FEATURES, shap)
        ]
        return chance, sorted(reasons, key=lambda r: -abs(r["points"]))

    def save(self, folder: Path = ARTIFACTS) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        # LightGBM's own text format. Loading it runs no code, unlike a pickle.
        (folder / "win_model.txt").write_text(self.booster.model_to_string(), newline="\n")
        (folder / "win_model.json").write_text(json.dumps(self.details, indent=2), newline="\n")

    @classmethod
    def load(cls, folder: Path = ARTIFACTS) -> "WinModel":
        text = (folder / "win_model.txt").read_text()
        return cls(lgb.Booster(model_str=text), json.loads((folder / "win_model.json").read_text()))
