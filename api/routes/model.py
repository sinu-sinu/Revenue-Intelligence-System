"""The win model: its test results, its inputs, and live predictions."""

from fastapi import APIRouter, Depends, HTTPException

from api.routes.deals import require_model
from api.schemas.deal import DealFacts, ModelReport, Prediction
from app.services.data_loader import data_loader

router = APIRouter(prefix="/model", tags=["model"], dependencies=[Depends(require_model)])


@router.get("", response_model=ModelReport)
def get_model():
    """How the model did on deals it was not trained on."""
    details = data_loader.model.details
    return ModelReport(**{**details, **details["metrics"]})


@router.get("/options", response_model=dict[str, list[str]])
def get_options():
    """Choices the model was trained on, for filters and the prediction form."""
    return data_loader.options()


@router.post("/predict", response_model=Prediction)
def predict(deal: DealFacts):
    """Score one deal. Nothing is stored."""
    unknown = [
        f"{field} '{getattr(deal, field)}'"
        for field, choices in data_loader.options().items()
        if getattr(deal, field) not in choices
    ]
    if unknown:
        raise HTTPException(422, f"The model was not trained on {', '.join(unknown)}.")
    chance, reasons = data_loader.model.explain(deal.model_dump())
    return Prediction(
        win_chance=chance,
        average=data_loader.model.details["metrics"]["test_win_rate"],
        reasons=reasons,
    )
