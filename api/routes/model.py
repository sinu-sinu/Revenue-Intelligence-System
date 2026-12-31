"""The active win model: its test results, its fields, and live predictions."""

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException

from api.routes.deals import ready
from api.schemas.deal import ModelReport, Prediction, PredictRequest
from app.services.data_loader import DataLoader
from app.services.dataset_store import SAMPLE, datasets
from models.win_model import is_blank, to_number

router = APIRouter(prefix="/model", tags=["model"])


@router.get("", response_model=ModelReport)
def get_model(data: DataLoader = Depends(ready)):
    """What the model reads, and how it did on deals it was not trained on."""
    dataset_id = SAMPLE if data.folder == datasets.sample_folder else data.folder.name
    return ModelReport(id=dataset_id, sample=dataset_id == SAMPLE, **data.model.details)


@router.post("/predict", response_model=Prediction)
def predict(request: PredictRequest, data: DataLoader = Depends(ready)):
    """Score one deal. Nothing is stored."""
    fields = {f["key"]: f for f in data.model.fields}
    unknown = [k for k in request.facts if k not in fields]
    if unknown:
        raise HTTPException(422, f"The model has no fact named {', '.join(unknown)}.")
    facts = {key: request.facts.get(key) for key in fields}
    for key, value in facts.items():
        if fields[key]["type"] == "number" and not is_blank(value):
            number = to_number(value)
            if number != number or (key == "amount" and number < 0):
                raise HTTPException(422, f"{fields[key]['label']} must be a number.")
    deal = pd.DataFrame([facts], dtype=object)
    gaps = data.model.cannot_judge(deal)[0]
    if gaps:
        raise HTTPException(422, f"Fill in {', '.join(gaps)}.")
    chance, reasons = data.model.explain(deal)[0]
    return Prediction(
        win_chance=chance,
        average=data.model.details["metrics"]["test_win_rate"],
        reasons=reasons,
    )
