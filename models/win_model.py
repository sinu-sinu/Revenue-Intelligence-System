"""Chance that a sales deal is won, with the reasons behind each estimate.

A LightGBM model plus a calibration step that turns its score into a probability. The
facts it reads are described by a list of fields saved with the model, so the same code
serves IBM's sample and any company's own deals:

    {"key": "region", "label": "Region", "type": "choice", "choices": ["Midwest", ...]}
    {"key": "amount", "label": "Deal size", "type": "number", "starts": [1, 5000, ...],
     "names": ["No amount", "Under $5,000", ...]}

A choice with "ordered": true is a scale, such as None, Low, High.

A number counts only through the range it falls in. In IBM's data, deals with an exact
amount won far more often than round ones of the same size, probably because the figure
was corrected after the win. The digits would give the result away.
"""

import json
import math
import re
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

BLANKS = {"", "na", "n/a", "#n/a", "nan", "null"}
_NUMBER = re.compile(r"\(?[-+]?[$€£¥₹]?\s?[-+]?[\d.,\s]*\d[\d.,\s]*(e[-+]?\d+)?\s?[%$€£¥₹]?\)?", re.IGNORECASE)


def sigmoid(score):
    return 1 / (1 + np.exp(-np.asarray(score, dtype=float)))


def simplify(name: str) -> str:
    """Compare column names and values without case, spaces or punctuation."""
    return "".join(c for c in str(name).casefold() if c.isalnum())


def is_blank(value) -> bool:
    return value is None or str(value).strip().casefold() in BLANKS


def to_number(value, decimal_comma: bool = False) -> float:
    """Read "$5,000", "5000.00" or "(200)". Anything unreadable is NaN."""
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(value) else math.nan
    if is_blank(value):
        return math.nan
    text = str(value).strip()
    if not _NUMBER.fullmatch(text):
        return math.nan
    text = re.sub(r"[\s$€£¥₹%]", "", text)
    text = text.replace(".", "").replace(",", ".") if decimal_comma else text.replace(",", "")
    negative = text.startswith("(") and text.endswith(")")
    try:
        number = float(text.strip("()"))
    except ValueError:
        return math.nan
    if not math.isfinite(number):
        return math.nan
    return -number if negative else number


def encode_field(field: dict, values: pd.Series) -> np.ndarray:
    """Numbers for LightGBM. A blank, or a choice it never saw, counts as missing."""
    if field["type"] == "number":
        numbers = values.map(to_number).to_numpy(dtype=float)
        return np.where(np.isnan(numbers), np.nan, np.digitize(numbers, field["starts"]))
    codes = {}
    for i, choice in enumerate(field["choices"]):
        codes.setdefault(str(choice).strip().casefold(), i)
    return values.map(lambda v: codes.get(str(v).strip().casefold(), math.nan)).to_numpy(dtype=float)


class WinModel:
    def __init__(self, booster: lgb.Booster, details: dict):
        self.booster = booster
        self.details = details  # fields, calibration, test results and training facts

    @property
    def fields(self) -> list[dict]:
        return self.details["fields"]

    def encode(self, deals: pd.DataFrame) -> np.ndarray:
        return np.column_stack([encode_field(f, deals[f["key"]]) for f in self.fields])

    def _score(self, encoded: np.ndarray) -> np.ndarray:
        raw = self.booster.predict(encoded, raw_score=True)
        return self.details["slope"] * raw + self.details["intercept"]

    def predict(self, deals: pd.DataFrame) -> np.ndarray:
        """Chance of winning each deal, from 0 to 1."""
        return sigmoid(self._score(self.encode(deals)))

    def explain(self, deals: pd.DataFrame) -> list[tuple[float, list[dict]]]:
        """Each deal's chance, and how many points each fact adds to it or takes away.

        A fact's points are the gap between the estimate and the same estimate without
        that fact's SHAP value. They show size and direction and do not sum to the chance.
        """
        if deals.empty:
            return []
        encoded = self.encode(deals)
        shap = self.booster.predict(encoded, pred_contrib=True)[:, :-1] * self.details["slope"]
        scores = self._score(encoded)
        chances = sigmoid(scores)
        points = 100 * (chances[:, None] - sigmoid(scores[:, None] - shap))
        explained = []
        for i, facts in enumerate(deals.to_dict("records")):
            reasons = [
                {
                    "feature": field["key"],
                    "label": field["label"],
                    "value": self._describe(field, facts[field["key"]], encoded[i, j]),
                    "points": round(float(points[i, j]), 1),
                }
                for j, field in enumerate(self.fields)
            ]
            reasons.sort(key=lambda r: -abs(r["points"]))
            explained.append((float(chances[i]), reasons))
        return explained

    def cannot_judge(self, deals: pd.DataFrame) -> list[list[str]]:
        """For each deal, the facts it lacks that every training deal had.

        An unknown choice is fine: the model groups it with the ones it rarely saw. A number
        or a scale is not, because LightGBM would read the gap as its lowest value.
        """
        gaps = np.isnan(self.encode(deals)) if len(deals) else np.empty((0, len(self.fields)))
        needed = [
            not f.get("blanks") and (f["type"] == "number" or bool(f.get("ordered")))
            for f in self.fields
        ]
        return [
            [f["label"] for f, gap, need in zip(self.fields, row, needed) if gap and need]
            for row in gaps
        ]

    @staticmethod
    def _describe(field: dict, value, code: float) -> str:
        if math.isnan(code):
            return "Blank" if is_blank(value) else f"{value} (new to the model)"
        return str(field["names" if field["type"] == "number" else "choices"][int(code)])

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        # LightGBM's own text format. Loading it runs no code, unlike a pickle.
        (folder / "model.txt").write_text(
            self.booster.model_to_string(), encoding="utf-8", newline="\n"
        )
        (folder / "model.json").write_text(
            json.dumps(self.details, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n"
        )

    @classmethod
    def load(cls, folder: Path) -> "WinModel":
        text = (folder / "model.txt").read_text(encoding="utf-8")
        details = json.loads((folder / "model.json").read_text(encoding="utf-8"))
        return cls(lgb.Booster(model_str=text), details)
