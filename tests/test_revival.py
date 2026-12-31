from datetime import datetime

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from api.schemas.forecast import ForecastRequest
from core.forecasting.revenue_forecast import RevenueForecast
from models.inference.predict import DealPredictor


@pytest.mark.parametrize("weeks", [1, 4, 8, 12, 26, 52])
def test_weekly_forecast_horizon(weeks):
    deals = pd.DataFrame({
        "opportunity_id": ["A"],
        "win_probability": [1.0],
        "product_sales_price": [100],
        "days_p10": [30],
        "days_p50": [31],
        "days_p90": [32],
    })
    forecast = RevenueForecast(n_simulations=100).generate_forecast(deals, weeks)
    assert len(forecast.periods) == weeks
    assert forecast.p50[-1] == (0 if weeks <= 4 else 100)
    assert all(lo <= mid <= hi for lo, mid, hi in zip(
        forecast.p10, forecast.p50, forecast.p90
    ))


def test_partial_month_excludes_out_of_window_wins():
    totals = RevenueForecast()._aggregate_by_period(
        np.array([[34], [35]]), np.array([10, 50]), np.ones((2, 1), dtype=bool),
        datetime(2017, 1, 1), horizon_days=35, period="month",
    )
    assert totals.cumulative_p50.tolist() == [0, 10]


def test_invalid_period():
    with pytest.raises(ValidationError):
        ForecastRequest(period="year")


def test_no_artifacts_does_not_report_success(tmp_path):
    assert not DealPredictor(models_dir=tmp_path).load_models()


def test_repeatable_demo():
    deals = pd.read_csv("dataset/sales_pipeline.csv")
    sample = deals[deals.deal_stage == "Engaging"].head(5)
    predictor = DealPredictor()
    first = predictor.predict_batch(sample)
    assert len(first) == 5
    pd.testing.assert_frame_equal(first, predictor.predict_batch(sample))
