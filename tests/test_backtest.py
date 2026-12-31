from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models.evaluation.backtest import HORIZON, label, load_events, make_folds, snapshot

CUTOFF = pd.Timestamp("2017-08-01")


@pytest.fixture(scope="module")
def events():
    return load_events(Path("dataset"))


def test_open_cohort_matches_the_audit(events):
    assert len(snapshot(events, CUTOFF)) == 2257
    assert len(snapshot(events, pd.Timestamp("2017-12-01"))) == 2119


def test_later_events_do_not_change_earlier_features(events):
    before = snapshot(events, CUTOFF)
    changed = events.copy()
    later = ~(changed.close_date < CUTOFF)
    rng = np.random.default_rng(0)
    changed.loc[later, "deal_stage"] = rng.choice(["Won", "Lost", "Engaging"], later.sum())
    changed.loc[later, "close_date"] = CUTOFF + pd.to_timedelta(
        rng.integers(0, 90, later.sum()), unit="D"
    )
    changed.loc[later, "close_value"] = 1e9
    # Deals that did not exist yet must not matter either.
    future = changed.engage_date >= CUTOFF
    changed.loc[future, "sales_agent"] = "Someone else"
    pd.testing.assert_frame_equal(before, snapshot(changed, CUTOFF))


def test_label_window_edges():
    events = pd.DataFrame({
        "opportunity_id": list("ABCD"),
        "deal_stage": ["Won", "Won", "Lost", "Engaging"],
        "close_date": [CUTOFF, CUTOFF + HORIZON, CUTOFF, pd.NaT],
        "close_value": [10.0, 10.0, 0.0, np.nan],
    })
    labelled = label(events, events[["opportunity_id"]], CUTOFF)
    assert labelled.won.tolist() == [True, False, False, False]
    assert labelled.won_value.tolist() == [10, 0, 0, 0]


def test_every_label_matures_before_the_next_block(events):
    record_end = events.close_date.max() + pd.Timedelta(days=1)
    folds = make_folds(events.close_date.min(), record_end)
    assert [f.quarter for f in folds] == ["2017Q3", "2017Q4"]
    for fold in folds:
        assert max(fold.train) + HORIZON <= min(fold.tune)
        assert max(fold.tune) + HORIZON <= min(fold.calibrate)
        assert max(fold.calibrate) + HORIZON <= min(fold.test)
        assert max(fold.test) + HORIZON <= record_end
        assert min(fold.train) >= events.close_date.min()
