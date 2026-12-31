"""Schemas for scored deals, the win model and its datasets."""

from typing import Literal, Optional

from pydantic import BaseModel, Field

Fact = str | float | None


class Reason(BaseModel):
    feature: str
    label: str
    value: str
    points: float = Field(..., description="Percentage points this fact adds or takes away")


class DealSummary(BaseModel):
    opportunity_id: str
    facts: dict[str, Fact]
    win_chance: float = Field(..., ge=0, le=1)
    won: bool = Field(..., description="What really happened")


class DealDetail(DealSummary):
    reasons: list[Reason]


class DealListResponse(BaseModel):
    deals: list[DealSummary]
    total: int = Field(..., description="Deals matching the filters")
    limit: int
    offset: int
    expected_wins: float = Field(..., description="Sum of the win chances")
    actual_wins: int


class PredictRequest(BaseModel):
    facts: dict[str, Fact] = Field(..., description="A value for each field key. Null is blank")


class Prediction(BaseModel):
    win_chance: float = Field(..., ge=0, le=1)
    average: float = Field(..., description="Win rate across the test deals")
    reasons: list[Reason]


class ModelField(BaseModel):
    key: str
    label: str
    type: Literal["choice", "number"]
    ordered: bool = False
    choices: list[str] = []
    names: list[str] = Field([], description="A number's ranges, lowest first")
    blanks: bool = Field(..., description="Whether it learned from deals without this fact")


class Performance(BaseModel):
    auc: float = Field(..., description="0.5 is guessing, 1 is perfect ranking")
    brier: float = Field(..., description="Average squared error. Lower is better")
    top_tenth_win_rate: float


class Tenth(BaseModel):
    tenth: int
    deals: int
    predicted: float
    won: float


class Metrics(BaseModel):
    """How the model did on deals it was not trained on."""

    test_deals: int
    test_win_rate: float
    average_prediction: float
    model: Performance
    strongest: str = Field(..., description="Label of the fact that predicts best on its own")
    strongest_alone: Performance
    without_strongest: Performance
    average_only: Performance
    tenths: list[Tenth]


class ModelReport(BaseModel):
    id: str
    sample: bool
    name: str
    currency: str
    trained_at: str
    fields: list[ModelField]
    deals: dict[Literal["train", "calibrate", "test"], int]
    ordered_by: Optional[str] = Field(..., description="Null if the order was unknown")
    example: dict[str, Fact] = Field(..., description="A test deal close to the average chance")
    left_out: list[str]
    notes: list[str]
    metrics: Metrics


class DatasetSummary(BaseModel):
    id: str
    name: str
    sample: bool
    active: bool
    problem: Optional[str] = None
    trained_at: Optional[str] = None
    closed_deals: int = 0
    facts: list[str] = []
    top_tenth_win_rate: Optional[float] = None
    test_win_rate: Optional[float] = None


class Column(BaseModel):
    name: str
    kind: Literal["choice", "number", "date", "blank"]
    distinct: int
    blank: float
    examples: list[str]
    values: list[str]
    day_first: Optional[bool]
    ambiguous_dates: bool
    tick: bool
    why_not: Optional[str]


class Guess(BaseModel):
    result: Optional[str]
    won: list[str]
    lost: list[str]
    amount: Optional[str]
    created: Optional[str]
    deal_id: Optional[str]
    facts: list[str]


class Inspection(BaseModel):
    draft: str
    rows: int
    columns: list[Column]
    guess: Guess


class LearnRequest(BaseModel):
    draft: str
    name: str = Field(..., min_length=1, max_length=60)
    currency: str = Field("USD", pattern="^[A-Z]{3}$")
    result: str
    won: list[str]
    lost: list[str]
    facts: list[str]
    amount: Optional[str] = None
    created: Optional[str] = None
    day_first: Optional[bool] = None
    deal_id: Optional[str] = None
    keep: list[str] = Field([], description="Facts to keep although they may give the result away")


class Suspect(BaseModel):
    key: str
    label: str
    why: str


class LearnResult(BaseModel):
    status: Literal["ready", "review", "no_signal"]
    id: Optional[str] = None
    suspects: list[Suspect] = []
    skipped: dict[str, int]
    metrics: Optional[Metrics] = None


class Rename(BaseModel):
    name: str = Field(..., min_length=1, max_length=60)


class Activate(BaseModel):
    id: str
