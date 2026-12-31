"""Train and test a win model on closed deals, whichever company they come from.

Deals arrive oldest first, when their order is known:

    first 60% train -> next 15% calibrate -> last 25% test

The test deals play no part in training or in choosing the model.
"""

import math
from dataclasses import dataclass, field
from datetime import datetime

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from models.win_model import WinModel, encode_field, is_blank, to_number

SAMPLE_SIZE = 2000
SEED = 42
MIN_DEALS, MIN_EACH = 400, 100
MAX_CHOICES = 100
# A single fact that ranks deals this well was almost certainly filled in after closing.
GIVEAWAY_AUC = 0.9
GIVEAWAY_BLANKS = 0.5

SETTINGS = {
    "num_leaves": 15,
    "min_child_samples": 100,
    "n_estimators": 300,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
}
SYMBOLS = {"USD": "$", "EUR": "€", "GBP": "£", "JPY": "¥", "INR": "₹"}


class TrainingError(ValueError):
    """These deals cannot train a model. The message says why."""


@dataclass
class Dataset:
    """Closed deals plus the description of their facts.

    `deals` has opportunity_id, won, and one column per field key.
    """

    name: str
    currency: str
    deals: pd.DataFrame
    fields: list[dict]
    ordered_by: str | None = None  # None means the order is unknown
    left_out: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)  # limits specific to this data
    source: dict = field(default_factory=dict)


@dataclass
class Result:
    model: WinModel
    sample: pd.DataFrame  # test deals the app shows, next to what really happened
    useful: bool  # beats both simple methods


def split(deals: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    a, b = int(0.60 * len(deals)), int(0.75 * len(deals))
    return deals[:a], deals[a:b], deals[b:]


def _round_start(value: float) -> float:
    """One significant figure, so ranges start at 20,000 rather than 19,874."""
    if value == 0:
        return 0
    size = 10.0 ** math.floor(math.log10(abs(value)))
    rounded = round(value / size) * size
    return int(rounded) if rounded == int(rounded) else float(f"{rounded:.6g}")


def range_names(starts: list[float], currency: str | None, zero: bool = False) -> list[str]:
    symbol = "" if currency is None else SYMBOLS.get(currency, f"{currency} ")

    def show(value):
        return f"{symbol}{value:,}" if value >= 0 else f"-{symbol}{-value:,}"

    if not starts:
        return ["Any value"]
    whole = all(isinstance(s, int) for s in starts)
    names = [f"Under {show(starts[0])}"]
    for low, high in zip(starts, starts[1:]):
        last = high - 1 if whole else high
        names.append(show(low) if low == last else f"{show(low)} to {show(last)}")
    names.append(f"{show(starts[-1])} or more")
    if zero:  # the first range starts just above nothing
        names[0] = "No amount"
        names[1] = f"Under {show(starts[1])}" if len(starts) > 1 else "Any amount"
    return names


def describe_fields(fields: list[dict], train: pd.DataFrame, currency: str) -> list[dict]:
    """Fill in each field's choices or ranges from the training deals alone."""
    described = []
    for item in fields:
        item = dict(item)
        values = train[item["key"]]
        if item["type"] == "choice" and "choices" not in item:
            kept = values[~values.map(is_blank)].astype(str).str.strip()
            kept = kept.groupby(kept.str.casefold()).agg(["first", "size"])
            item["choices"] = sorted(kept.nlargest(MAX_CHOICES, "size")["first"])
        if item["type"] == "number":
            money = item["key"] == "amount"
            numbers = values.map(to_number).dropna()
            distinct = sorted(numbers.unique())
            if "starts" in item:
                pass
            elif not money and len(distinct) <= 10:
                item["starts"] = [int(v) if v == int(v) else float(v) for v in distinct[1:]]
                item["names"] = [f"{v:,g}" for v in distinct] or ["Any value"]
            else:
                spread = numbers[numbers > 0] if money else numbers
                cuts = np.quantile(spread, np.arange(1, 9) / 9) if len(spread) else []
                item["starts"] = sorted({_round_start(float(c)) for c in cuts} - {1 if money else None})
                if money:  # a zero amount is its own range
                    item["starts"] = [1, *[s for s in item["starts"] if s > 1]]
            item.setdefault(
                "names", range_names(item["starts"], currency if money else None, zero=money)
            )
        # Without blanks to learn from, LightGBM would read a blank as the lowest range.
        item["blanks"] = bool(np.isnan(encode_field(item, values)).any())
        described.append(item)
    return described


def fit(train: pd.DataFrame, calibrate: pd.DataFrame, fields: list[dict], without: str | None = None) -> WinModel:
    """`fields` must be described. `without` blanks one of them, to see what it is worth."""
    draft = WinModel(None, {"fields": fields})

    def encode(deals):
        encoded = draft.encode(deals)
        for i, item in enumerate(fields):
            if item["key"] == without:
                encoded[:, i] = 0  # a constant column cannot be split on
        return encoded

    # Small files need smaller groups, or the trees could not split at all.
    settings = SETTINGS | {"min_child_samples": max(20, min(100, len(train) // 200))}
    model = lgb.LGBMClassifier(**settings, random_state=SEED, n_jobs=4, deterministic=True,
                               force_row_wise=True, verbose=-1)
    categorical = [
        i for i, f in enumerate(fields) if f["type"] == "choice" and not f.get("ordered")
    ]
    model.fit(encode(train), train.won, categorical_feature=categorical)
    raw = model.booster_.predict(encode(calibrate), raw_score=True).reshape(-1, 1)
    calibration = LogisticRegression().fit(raw, calibrate.won)
    return WinModel(model.booster_, {
        "fields": fields,
        "slope": float(calibration.coef_[0, 0]),
        "intercept": float(calibration.intercept_[0]),
        "settings": settings,
    })


def measure(won: np.ndarray, chance: np.ndarray) -> dict:
    top = np.argsort(-chance, kind="stable")[: max(1, len(won) // 10)]
    return {
        "auc": round(float(roc_auc_score(won, chance)), 3),
        "brier": round(float(np.mean((chance - won) ** 2)), 4),
        "top_tenth_win_rate": round(float(won[top].mean()), 3),
    }


def beats_guessing(won: np.ndarray, chance: np.ndarray, average: float) -> bool:
    """Whether the error is lower than always guessing the average by more than luck allows.

    On a few hundred test deals, a model that knows nothing can come out ahead by a hair.
    """
    saved = (average - won) ** 2 - (chance - won) ** 2
    return bool(saved.mean() > 3 * saved.std(ddof=1) / math.sqrt(len(won)))


def _win_rates(item: dict, seen: pd.DataFrame, other: pd.DataFrame) -> np.ndarray:
    """Win rate of each deal's group, learned from `seen`. Groups under 20 deals count little."""
    average = seen.won.mean()
    code = pd.Series(encode_field(item, seen[item["key"]])).fillna(-1).to_numpy()
    groups = pd.DataFrame({"code": code, "won": seen.won.to_numpy()}).groupby("code").won
    rates = (groups.sum() + 20 * average) / (groups.size() + 20)
    codes = pd.Series(encode_field(item, other[item["key"]])).fillna(-1)
    return codes.map(rates).fillna(average).to_numpy()


def giveaways(fields: list[dict], seen: pd.DataFrame) -> list[dict]:
    """Facts that almost reveal the result, so were probably filled in after closing."""
    found = []
    won = seen.won.to_numpy()
    for item in fields:
        blank = seen[item["key"]].map(is_blank).to_numpy()
        gap = blank[won].mean() - blank[~won].mean()
        if abs(gap) > GIVEAWAY_BLANKS:
            side, share = ("won", blank[won].mean()) if gap > 0 else ("lost", blank[~won].mean())
            why = f"It is blank for {share:.0%} of {side} deals, far more than for the others."
        elif roc_auc_score(won, _win_rates(item, seen, seen)) > GIVEAWAY_AUC:
            why = "On its own, it separates won deals from lost ones almost perfectly."
        else:
            continue
        found.append({"key": item["key"], "label": item["label"], "why": why})
    return found


def evaluate(model: WinModel, train, calibrate, test) -> dict:
    won, chance = test.won.to_numpy(), model.predict(test)
    seen = pd.concat([train, calibrate])

    held = calibrate.won.to_numpy()
    strongest = min(
        model.fields, key=lambda f: float(np.mean((_win_rates(f, train, calibrate) - held) ** 2))
    )
    reduced = fit(train, calibrate, model.fields, without=strongest["key"])
    blanked = reduced.encode(test)
    blanked[:, model.fields.index(strongest)] = 0

    order = np.argsort(-chance, kind="stable")
    tenths = [
        {"tenth": i + 1, "deals": len(rows), "predicted": round(float(chance[rows].mean()), 3),
         "won": round(float(won[rows].mean()), 3)}
        for i, rows in enumerate(np.array_split(order, 10))
    ]
    return {
        "test_deals": len(test),
        "test_win_rate": round(float(won.mean()), 3),
        "average_prediction": round(float(chance.mean()), 3),
        "model": measure(won, chance),
        "strongest": strongest["label"],
        "strongest_alone": measure(won, _win_rates(strongest, seen, test)),
        "without_strongest": measure(won, 1 / (1 + np.exp(-reduced._score(blanked)))),
        "average_only": {
            "auc": 0.5,
            "brier": round(float(np.mean((seen.won.mean() - won) ** 2)), 4),
            "top_tenth_win_rate": round(float(won.mean()), 3),
        },
        "tenths": tenths,
    }


def check_size(deals: pd.DataFrame) -> None:
    wins = int(deals.won.sum())
    losses = len(deals) - wins
    if len(deals) < MIN_DEALS or min(wins, losses) < MIN_EACH:
        raise TrainingError(
            f"The file has {wins:,} won and {losses:,} lost deals. The model needs at least "
            f"{MIN_DEALS} closed deals, with {MIN_EACH} or more of each."
        )


def prepare(dataset: Dataset) -> tuple[pd.DataFrame, list[dict]]:
    """Order the deals, check there are enough, and describe the fields."""
    deals = dataset.deals.reset_index(drop=True)
    check_size(deals)
    if not dataset.fields:
        raise TrainingError("Choose at least one fact to learn from.")
    if dataset.ordered_by is None:
        deals = deals.sample(frac=1, random_state=SEED).reset_index(drop=True)
    parts = split(deals)
    if any(part.won.nunique() < 2 for part in parts):
        raise TrainingError(
            "Wins and losses are too unevenly spread over time: one part of the history has "
            "only one of them. Add a longer history."
        )
    return deals, describe_fields(dataset.fields, parts[0], dataset.currency)


def train(dataset: Dataset, prepared: tuple[pd.DataFrame, list[dict]] | None = None) -> Result:
    deals, fields = prepared or prepare(dataset)
    first, calibrate, test = split(deals)
    model = fit(first, calibrate, fields)
    metrics = evaluate(model, first, calibrate, test)
    model.details = {
        "name": dataset.name,
        "currency": dataset.currency,
        **model.details,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "deals": {"train": len(first), "calibrate": len(calibrate), "test": len(test)},
        "ordered_by": dataset.ordered_by,
        "left_out": dataset.left_out,
        "notes": dataset.notes,
        "source": dataset.source,
        "metrics": metrics,
    }
    sample = test.sample(min(SAMPLE_SIZE, len(test)), random_state=SEED)
    sample = sample.sort_values("opportunity_id")[["opportunity_id", *(f["key"] for f in fields), "won"]]
    sample = sample.assign(win_chance=model.predict(sample).round(4))
    # The form starts with a real deal whose chance is close to the average.
    nearest = sample.loc[(sample.win_chance - metrics["test_win_rate"]).abs().idxmin()]
    model.details["example"] = {
        f["key"]: None if is_blank(nearest[f["key"]])
        else to_number(nearest[f["key"]]) if f["type"] == "number" else str(nearest[f["key"]])
        for f in fields
    }
    average = pd.concat([first, calibrate]).won.mean()
    useful = (
        beats_guessing(test.won.to_numpy(), model.predict(test), average)
        and metrics["model"]["brier"] < metrics["strongest_alone"]["brier"]
    )
    return Result(model, sample, useful)


def save(result: Result, folder) -> None:
    result.model.save(folder)
    result.sample.to_csv(folder / "deals.csv", index=False, encoding="utf-8", lineterminator="\n")
