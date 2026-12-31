"""Test deals scored by the win model."""

from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query

from api.schemas.deal import DealDetail, DealListResponse
from app.services.data_loader import data_loader


def require_model():
    """Refuse with a reason, so a missing file never looks like an empty pipeline."""
    status = data_loader.status()
    if status.state in ("missing", "malformed"):
        raise HTTPException(status_code=503, detail=status.message)


router = APIRouter(prefix="/deals", tags=["deals"], dependencies=[Depends(require_model)])


@router.get("", response_model=DealListResponse)
def list_deals(
    product: Optional[list[str]] = Query(None),
    region: Optional[list[str]] = Query(None),
    channel: Optional[list[str]] = Query(None),
    min_chance: int = Query(0, ge=0, le=100, description="Percent"),
    max_chance: int = Query(100, ge=0, le=100, description="Percent"),
    sort_by: Literal[
        "opportunity_id", "product", "region", "channel", "amount", "win_chance", "won"
    ] = "win_chance",
    sort_order: Literal["asc", "desc"] = "desc",
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0, description="Rows to skip"),
):
    """List deals with optional filters. Totals cover every matching deal, not one page."""
    deals = data_loader.filter(product, region, channel, min_chance / 100, max_chance / 100)
    # Break ties by ID so pages never repeat or skip a deal
    keys = list(dict.fromkeys([sort_by, "opportunity_id"]))
    page = deals.sort_values(keys, ascending=[sort_order == "asc", True][: len(keys)])
    return DealListResponse(
        deals=page.iloc[offset : offset + limit].to_dict("records"),
        total=len(deals),
        limit=limit,
        offset=offset,
        amount=float(deals.amount.sum()),
        expected_wins=float(deals.win_chance.sum()),
        actual_wins=int(deals.won.sum()),
    )


@router.get("/{deal_id}", response_model=DealDetail)
def get_deal(deal_id: str):
    """One deal, with what raised and lowered its chance."""
    deal = data_loader.get_deal(deal_id)
    if deal is None:
        raise HTTPException(status_code=404, detail=f"Deal {deal_id} not found")
    _, reasons = data_loader.model.explain(deal)
    return DealDetail(**deal, reasons=reasons)
