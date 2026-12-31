"""Schemas for scored deals and the win model."""

from typing import Literal

from pydantic import BaseModel, Field


class DealFacts(BaseModel):
    """What the model reads."""

    product: str
    region: str
    channel: str
    competitor: str
    amount: float = Field(..., ge=0, le=1e12, description="Deal amount in USD")
    client_history_band: int = Field(..., ge=0, le=4, description="Purchases in the past two years, from 0 (none) to 4 (highest band)")


class DealSummary(DealFacts):
    opportunity_id: str
    win_chance: float = Field(..., ge=0, le=1)
    won: bool = Field(..., description="What really happened")


class Reason(BaseModel):
    feature: str
    label: str
    value: str | float
    points: float = Field(..., description="Percentage points this fact adds or takes away")


class DealDetail(DealSummary):
    reasons: list[Reason]


class DealListResponse(BaseModel):
    deals: list[DealSummary]
    total: int = Field(..., description="Deals matching the filters")
    limit: int
    offset: int
    amount: float = Field(..., description="Amount of all matching deals")
    expected_wins: float = Field(..., description="Sum of the win chances")
    actual_wins: int


class Prediction(BaseModel):
    win_chance: float = Field(..., ge=0, le=1)
    average: float = Field(..., description="Win rate across the test deals")
    reasons: list[Reason]


class Score(BaseModel):
    auc: float = Field(..., description="0.5 is guessing, 1 is perfect ranking")
    brier: float = Field(..., description="Average squared error. Lower is better")
    top_tenth_win_rate: float


class Tenth(BaseModel):
    tenth: int
    deals: int
    predicted: float
    won: float


class ModelReport(BaseModel):
    """How the model did on deals it was not trained on."""

    trained_at: str
    deals: dict[Literal["train", "calibrate", "test"], int]
    test_win_rate: float
    average_prediction: float
    model: Score
    baselines: dict[str, Score]
    without_past_purchases: Score
    tenths: list[Tenth]
    left_out: list[str]
