"""Test deals of the active dataset, scored by its win model."""

from typing import Literal, Optional

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query

from api.schemas.deal import DealDetail, DealListResponse, DealSummary
from app.services.data_loader import DataLoader
from app.services.dataset_store import datasets


def ready() -> DataLoader:
    """The active dataset. Refuses with a reason, so a missing file never looks empty."""
    data = datasets.current()
    if data.status().state in ("missing", "malformed"):
        raise HTTPException(status_code=503, detail=data.status().message)
    return data


router = APIRouter(prefix="/deals", tags=["deals"])


def _summary(data: DataLoader, deal: dict) -> dict:
    facts = {f["key"]: deal[f["key"]] for f in data.model.fields}
    return {
        "opportunity_id": deal["opportunity_id"],
        "facts": {k: None if pd.isna(v) else v for k, v in facts.items()},
        "win_chance": deal["win_chance"],
        "won": deal["won"],
    }


@router.get("", response_model=DealListResponse)
def list_deals(
    data: DataLoader = Depends(ready),
    min_chance: int = Query(0, ge=0, le=100, description="Percent"),
    max_chance: int = Query(100, ge=0, le=100, description="Percent"),
    won: Optional[bool] = Query(None, description="Only deals that were won, or lost"),
    sort_by: str = Query("win_chance", description="opportunity_id, win_chance, won or a field key"),
    sort_order: Literal["asc", "desc"] = "desc",
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0, description="Rows to skip"),
):
    """List deals with optional filters. Totals cover every matching deal, not one page."""
    if sort_by not in data.deals.columns:
        raise HTTPException(422, f"There is no column named {sort_by} to sort by.")
    deals = data.filter(min_chance / 100, max_chance / 100, won)
    # Break ties by ID so pages never repeat or skip a deal
    keys = list(dict.fromkeys([sort_by, "opportunity_id"]))
    page = deals.sort_values(keys, ascending=[sort_order == "asc", True][: len(keys)])
    return DealListResponse(
        deals=[
            DealSummary(**_summary(data, d))
            for d in page.iloc[offset : offset + limit].to_dict("records")
        ],
        total=len(deals),
        limit=limit,
        offset=offset,
        expected_wins=float(deals.win_chance.sum()),
        actual_wins=int(deals.won.sum()),
    )


# IDs come from a person's file, so they may contain a slash.
@router.get("/{deal_id:path}", response_model=DealDetail)
def get_deal(deal_id: str, data: DataLoader = Depends(ready)):
    """One deal, with what raised and lowered its chance."""
    deal = data.get_deal(deal_id)
    if deal is None:
        raise HTTPException(status_code=404, detail=f"Deal {deal_id} not found")
    _, reasons = data.model.explain(pd.DataFrame([deal]))[0]
    return DealDetail(**_summary(data, deal), reasons=reasons)
