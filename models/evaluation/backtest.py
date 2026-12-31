"""Dated backtest: will an open deal be won in the next 28 days?

Each weekly cutoff rebuilds what was knowable that morning from the event dates.
Blocks run in time order, and every label in one block matures before the next starts:

    train -> tune -> calibrate -> held-out quarter

The model has to beat the strongest simple baseline in every held-out quarter.

    python -m models.evaluation.backtest --out experiments/backtest
"""

import argparse
import hashlib
import json
import platform
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression

HORIZON = pd.Timedelta(days=28)
WEEK = pd.Timedelta(days=7)
SEED = 42
FEATURES = [
    "age_days",
    "log_price",
    "owner_win_rate",
    "owner_closed",
    "product_win_rate",
    "days_to_quarter_end",
]
AGE_BINS = [-1, 7, 30, 60, 90, 120, np.inf]
GRID = [
    {"num_leaves": leaves, "min_child_samples": 200, "n_estimators": trees}
    for leaves in (4, 15)
    for trees in (50, 200)
]
BASELINES = ("constant", "previous_28_days", "age_band")


def load_events(folder: Path) -> pd.DataFrame:
    """Deals with an engagement date. List price stands in for an open deal's amount."""
    deals = pd.read_csv(
        folder / "sales_pipeline.csv", parse_dates=["engage_date", "close_date"]
    )
    prices = pd.read_csv(folder / "products.csv").set_index("product").sales_price
    deals["product"] = deals["product"].replace({"GTXPro": "GTX Pro"})
    deals["price"] = deals["product"].map(prices)
    if deals.price.isna().any():
        raise ValueError("Some products have no list price.")
    return deals.dropna(subset=["engage_date"]).reset_index(drop=True)


def snapshot(events: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Open deals and their features, using only events dated before the cutoff."""
    known = events[events.engage_date < cutoff]
    closed = known[known.close_date < cutoff]
    is_open = known.close_date.isna() | (known.close_date >= cutoff)
    rows = known.loc[is_open, ["opportunity_id", "sales_agent", "product", "price"]].copy()

    won = closed.deal_stage.eq("Won")
    overall = won.mean() if len(closed) else 0.5

    def history(column):
        # Shrink toward the rate known at the cutoff, with the weight of 20 deals.
        stats = won.groupby(closed[column]).agg(["sum", "size"])
        rate = (stats["sum"] + 20 * overall) / (stats["size"] + 20)
        return rows[column].map(rate).fillna(overall), rows[column].map(stats["size"]).fillna(0)

    rows["cutoff"] = cutoff
    rows["age_days"] = (cutoff - known.loc[is_open, "engage_date"]).dt.days
    rows["log_price"] = np.log1p(rows.price)
    rows["owner_win_rate"], rows["owner_closed"] = history("sales_agent")
    rows["product_win_rate"], _ = history("product")
    rows["days_to_quarter_end"] = (cutoff.to_period("Q").end_time.normalize() - cutoff).days
    return rows


def label(events: pd.DataFrame, rows: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Add what happened from the cutoff up to, not including, 28 days later."""
    outcome = events.set_index("opportunity_id").loc[rows.opportunity_id]
    won = (
        outcome.deal_stage.eq("Won")
        & (outcome.close_date >= cutoff)
        & (outcome.close_date < cutoff + HORIZON)
    ).to_numpy()
    return rows.assign(won=won, won_value=np.where(won, outcome.close_value, 0.0))


@dataclass(frozen=True)
class Fold:
    quarter: str
    train: list
    tune: list
    calibrate: list
    test: list


def make_folds(first_record: pd.Timestamp, record_end: pd.Timestamp) -> list[Fold]:
    """One fold per quarter with room for every block. record_end is exclusive."""
    folds = []
    start = first_record.to_period("Q").start_time
    while start < record_end:
        end = (start + pd.Timedelta(days=100)).to_period("Q").start_time
        # Two weekly cutoffs per block, each maturing before the next block starts.
        calibrate = [start - HORIZON - WEEK, start - HORIZON]
        tune = [calibrate[0] - HORIZON - WEEK, calibrate[0] - HORIZON]
        train = list(pd.date_range(end=tune[0] - HORIZON, periods=104, freq="7D"))
        train = [t for t in train if t >= first_record]
        test = [
            t for t in pd.date_range(start, end, freq="7D", inclusive="left")
            if t + HORIZON <= record_end
        ]
        if len(train) >= 4 and len(test) >= 4:
            folds.append(Fold(str(start.to_period("Q")), train, tune, calibrate, test))
        start = end
    return folds


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def _log_loss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(np.where(y, np.log(p), np.log(1 - p))))


def fit_model(train, tune, calibrate):
    """Choose settings on the tune block, fit Platt scaling on the calibration block."""
    candidates = []
    for params in GRID:
        model = lgb.LGBMClassifier(
            **params, learning_rate=0.05, random_state=SEED, deterministic=True,
            force_row_wise=True, n_jobs=4, verbose=-1,
        ).fit(train[FEATURES], train.won)
        candidates.append((_log_loss(tune.won, model.predict_proba(tune[FEATURES])[:, 1]), params, model))
    _, params, model = min(candidates, key=lambda c: c[0])
    scale = LogisticRegression(C=1e6).fit(
        _logit(model.predict_proba(calibrate[FEATURES])[:, 1]), calibrate.won
    )
    return params, lambda rows: scale.predict_proba(
        _logit(model.predict_proba(rows[FEATURES])[:, 1])
    )[:, 1]


def score(rows: pd.DataFrame, column: str, rng: np.random.Generator) -> dict:
    """Deal-level and dollar-level results for one set of predictions."""
    p, won = rows[column], rows.won
    weeks = []
    for _, week in rows.groupby("cutoff"):
        chance, price = week[column].to_numpy(), week.price.to_numpy()
        totals = (rng.random((1000, len(week))) < chance) @ price
        low, high = np.percentile(totals, [10, 90])
        actual = week.won_value.sum()
        weeks.append({
            "error": (chance * price).sum() - actual,
            "inside": low <= actual <= high,
            "width": high - low,
            # Break ties by ID, so a constant prediction does not depend on row order.
            "top_ten": week.sort_values([column, "opportunity_id"], ascending=[False, True])
            .won.head(10).mean(),
        })
    weeks = pd.DataFrame(weeks)
    bins = pd.cut(p, np.linspace(0, 1, 11), include_lowest=True)
    table = pd.DataFrame({"p": p, "won": won}).groupby(bins, observed=True).agg(
        predicted=("p", "mean"), observed=("won", "mean"), count=("won", "size")
    )
    return {
        "brier": float(((p - won) ** 2).mean()),
        "top_ten_precision": float(weeks.top_ten.mean()),
        "dollar_mae": float(weeks.error.abs().mean()),
        "dollar_bias": float(weeks.error.mean()),
        "interval_80_coverage": float(weeks.inside.mean()),
        "interval_80_width": float(weeks.width.mean()),
        "reliability": table.round(4).to_dict("records"),
    }


def block_interval(rows: pd.DataFrame, baseline: str, rng: np.random.Generator) -> list[float]:
    """90% bootstrap interval for the Brier difference, resampling 28-day blocks."""
    gain = (rows.model - rows.won) ** 2 - (rows[baseline] - rows.won) ** 2
    block = (rows.cutoff - rows.cutoff.min()) // HORIZON
    totals = gain.groupby(block).agg(["sum", "size"]).to_numpy()
    picks = rng.integers(0, len(totals), (2000, len(totals)))
    sampled = totals[picks].sum(axis=1)
    return [float(v) for v in np.percentile(sampled[:, 0] / sampled[:, 1], [5, 95])]


def run(events: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    first_record = events.close_date.min()
    record_end = events.close_date.max() + pd.Timedelta(days=1)
    folds = make_folds(first_record, record_end)
    if not folds:
        raise ValueError("Not enough dated history for a single held-out quarter.")
    cache = {}

    def block(cutoffs):
        for t in cutoffs:
            if t not in cache:
                cache[t] = label(events, snapshot(events, t), t)
        return pd.concat([cache[t] for t in cutoffs], ignore_index=True)

    quarters, predictions = [], []
    for fold in folds:
        rng = np.random.default_rng(SEED)
        train, tune, calibrate = block(fold.train), block(fold.tune), block(fold.calibrate)
        matured = pd.concat([train, tune, calibrate])
        params, predict = fit_model(train, tune, calibrate)

        test = block(fold.test)
        test["constant"] = matured.won.mean()
        # This one updates weekly, because the window it uses has just matured.
        test["previous_28_days"] = test.cutoff.map(
            {t: block([t - HORIZON]).won.mean() for t in fold.test}
        )
        by_age = matured.won.groupby(pd.cut(matured.age_days, AGE_BINS), observed=False).mean()
        test["age_band"] = (
            pd.cut(test.age_days, AGE_BINS).map(by_age).astype(float).fillna(matured.won.mean())
        )
        test["model"] = predict(test)

        results = {name: score(test, name, rng) for name in (*BASELINES, "model")}
        strongest = min(BASELINES, key=lambda b: results[b]["brier"])
        cheapest = min(BASELINES, key=lambda b: results[b]["dollar_mae"])
        interval = block_interval(test, strongest, rng)
        quarters.append({
            "quarter": fold.quarter,
            "cutoffs": {
                name: [f"{t:%Y-%m-%d}" for t in getattr(fold, name)]
                for name in ("train", "tune", "calibrate", "test")
            },
            "model_settings": params,
            "deal_weeks": len(test),
            "win_rate_28_days": float(test.won.mean()),
            "results": results,
            "strongest_brier_baseline": strongest,
            "strongest_dollar_baseline": cheapest,
            "brier_change_vs_strongest_90": interval,
            "model_wins": bool(
                interval[1] < 0
                and results["model"]["dollar_mae"] < results[cheapest]["dollar_mae"]
            ),
        })
        predictions.append(test.assign(quarter=fold.quarter))

    wins = sum(q["model_wins"] for q in quarters)
    report = {
        "question": "Won within 28 days, among deals open at a weekly cutoff",
        "quarters": quarters,
        "adopt_model": len(quarters) >= 2 and wins == len(quarters),
        "limits": [
            "Close and engagement dates are assumed to have been recorded on the day.",
            "List price stands in for the open amount.",
            "No stage history, CRM probability or manager forecast exists to compare with.",
            "Each quarter holds only three or four separate 28-day blocks.",
        ],
    }
    return report, pd.concat(predictions, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--out", type=Path, default=Path("experiments/backtest"))
    args = parser.parse_args()

    report, predictions = run(load_events(args.data_dir))
    columns = ["quarter", "cutoff", "opportunity_id", *BASELINES, "model", "won"]
    text = predictions[columns].round(8).to_csv(index=False, lineterminator="\n")

    def digest(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    report["provenance"] = {
        "data_sha256": {
            name: digest((args.data_dir / name).read_bytes().replace(b"\r\n", b"\n"))
            for name in ("sales_pipeline.csv", "products.csv")
        },
        "predictions_sha256": digest(text.encode()),
        "seed": SEED,
        "python": platform.python_version(),
        "packages": {m.__name__: m.__version__ for m in (lgb, np, pd, sklearn)},
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "predictions.csv").write_text(text, encoding="utf-8", newline="\n")
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    for q in report["quarters"]:
        print(f"\n{q['quarter']}  {q['deal_weeks']} deal-weeks, {q['win_rate_28_days']:.1%} won")
        for name, r in q["results"].items():
            print(
                f"  {name:17} Brier {r['brier']:.4f}  top ten {r['top_ten_precision']:.0%}"
                f"  dollar MAE ${r['dollar_mae']:,.0f}  bias ${r['dollar_bias']:,.0f}"
                f"  80% range held {r['interval_80_coverage']:.0%}"
            )
        low, high = q["brier_change_vs_strongest_90"]
        print(f"  model vs {q['strongest_brier_baseline']}: Brier change {low:+.4f} to {high:+.4f}")
    print(f"\nAdopt the model: {'yes' if report['adopt_model'] else 'no'}")


if __name__ == "__main__":
    main()
