"""Train, test and save the win model.

    python -m models.training.train_win_model

The data is IBM's "Sales Win/Loss" sample: 78,025 closed opportunities. It has no dates,
so deals are ordered by opportunity number, which is probably close to creation order:

    first 60% train -> next 15% calibrate -> last 25% test

The test deals play no part in training or in choosing the model.
"""

import argparse
import hashlib
import json
import urllib.request
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from models.win_model import ARTIFACTS, CATEGORICAL, FEATURES, WinModel

SOURCE_URL = (
    "https://raw.githubusercontent.com/vkrit/data-science-class/"
    "73782b28f91fc12131d96020fb7112028360f75c/WA_Fn-UseC_-Sales-Win-Loss.csv"
)
SOURCE_SHA256 = "31afdb83aa46b54f62f5cdbfe1ccf00f395266254a0249c96ceef8522cc12b24"
RAW = Path("data/raw/ibm_sales_win_loss.csv")
PREDICTIONS = Path("data/predictions/latest_predictions.csv")
SAMPLE_SIZE = 2000
SEED = 42

COLUMNS = {
    "Opportunity Number": "opportunity_id",
    "Supplies Subgroup": "product",
    "Region": "region",
    "Route To Market": "channel",
    "Competitor Type": "competitor",
    "Opportunity Amount USD": "amount",
    "Revenue From Client Past Two Years": "client_history_band",
    "Opportunity Result": "outcome",
}
# Only known once a deal has moved or closed, so a live prediction could not use them.
LEFT_OUT = [
    "Elapsed Days In Sales Stage",
    "Sales Stage Change Count",
    "Total Days Identified Through Closing",
    "Total Days Identified Through Qualified",
    "Ratio Days Identified To Total Days",
    "Ratio Days Validated To Total Days",
    "Ratio Days Qualified To Total Days",
]
# Client size was not recorded for the later half of the deals (always 1), and product
# group only repeats the product. Neither helped on the calibration deals.
SETTINGS = {
    "num_leaves": 15,
    "min_child_samples": 100,
    "n_estimators": 300,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
}


def fetch(path: Path = RAW) -> Path:
    """Download the data once, and refuse a file that is not the one tested here."""
    if not path.exists():
        print(f"Downloading {SOURCE_URL}")
        with urllib.request.urlopen(SOURCE_URL, timeout=60) as response:
            content = response.read()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError(f"{path} is not the expected file. Delete it and run this again.")
    return path


def load(path: Path) -> pd.DataFrame:
    # "None" is a competitor type here, not a blank.
    deals = pd.read_csv(path, usecols=list(COLUMNS), keep_default_na=False).rename(columns=COLUMNS)
    deals = deals.drop_duplicates("opportunity_id").sort_values("opportunity_id")
    deals["channel"] = deals["channel"].replace({"Fields Sales": "Field Sales"})
    deals["won"] = deals.pop("outcome").eq("Won")
    return deals.reset_index(drop=True)


def split(deals: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    a, b = int(0.60 * len(deals)), int(0.75 * len(deals))
    return deals[:a], deals[a:b], deals[b:]


def fit(train: pd.DataFrame, calibrate: pd.DataFrame, features=FEATURES) -> WinModel:
    categories = {c: sorted(train[c].unique()) for c in CATEGORICAL}

    def encode(deals):
        encoded = WinModel.encode(deals, categories)
        # A constant column cannot be split on, which is how an ablation drops one.
        for i, feature in enumerate(FEATURES):
            if feature not in features:
                encoded[:, i] = 0
        return encoded

    model = lgb.LGBMClassifier(**SETTINGS, random_state=SEED, n_jobs=4, deterministic=True,
                               force_row_wise=True, verbose=-1)
    model.fit(encode(train), train.won, feature_name=FEATURES,
              categorical_feature=list(range(len(CATEGORICAL))))
    raw = model.booster_.predict(encode(calibrate), raw_score=True).reshape(-1, 1)
    calibration = LogisticRegression().fit(raw, calibrate.won)
    return WinModel(model.booster_, {
        "categories": categories,
        "slope": float(calibration.coef_[0, 0]),
        "intercept": float(calibration.intercept_[0]),
    })


def measure(won: np.ndarray, chance: np.ndarray) -> dict:
    top = np.argsort(-chance, kind="stable")[: len(won) // 10]
    return {
        "auc": round(float(roc_auc_score(won, chance)), 3),
        "brier": round(float(np.mean((chance - won) ** 2)), 4),
        "top_tenth_win_rate": round(float(won[top].mean()), 3),
    }


def evaluate(model: WinModel, train, calibrate, test) -> dict:
    won, chance = test.won.to_numpy(), model.predict(test)
    seen = pd.concat([train, calibrate])
    by_history = seen.groupby("client_history_band").won.mean()
    no_history = fit(train, calibrate, [f for f in FEATURES if f != "client_history_band"])
    without = test.assign(client_history_band=0)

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
        "baselines": {
            "Win rate by past purchases": measure(
                won, test.client_history_band.map(by_history).to_numpy()
            ),
            "Always guess the average": {
                "auc": 0.5,
                "brier": round(float(np.mean((seen.won.mean() - won) ** 2)), 4),
                "top_tenth_win_rate": round(float(won.mean()), 3),
            },
        },
        "without_past_purchases": measure(won, no_history.predict(without)),
        "tenths": tenths,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS)
    parser.add_argument("--predictions", type=Path, default=PREDICTIONS)
    args = parser.parse_args()

    deals = load(fetch())
    train, calibrate, test = split(deals)
    model = fit(train, calibrate)
    metrics = evaluate(model, train, calibrate, test)

    best = min(b["brier"] for b in metrics["baselines"].values())
    if metrics["model"]["brier"] >= best:
        raise SystemExit("The model does not beat the simple baselines, so nothing was saved.")

    now = datetime.now().isoformat(timespec="seconds")
    model.details |= {
        "trained_at": now,
        "source": SOURCE_URL,
        "source_sha256": SOURCE_SHA256,
        "deals": {"train": len(train), "calibrate": len(calibrate), "test": len(test)},
        "settings": SETTINGS,
        "left_out": LEFT_OUT,
        "metrics": metrics,
    }
    model.save(args.artifacts)

    # The app shows a random part of the test deals, next to what really happened.
    sample = test.sample(SAMPLE_SIZE, random_state=SEED).sort_values("opportunity_id")
    sample = sample.assign(win_chance=model.predict(sample).round(4))
    args.predictions.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(args.predictions, index=False, lineterminator="\n")
    (args.predictions.parent / "predictions_metadata.json").write_text(
        json.dumps({"generated_at": now, "n_predictions": len(sample)}, indent=2), newline="\n"
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
