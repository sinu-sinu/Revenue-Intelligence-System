"""Pipeline exports and the changes between two of them."""

import os
from datetime import date, datetime
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from api.schemas.deal import Reason
from app.services.dataset_store import datasets
from app.services.deal_scores import Score, score
from core.changes.report import (
    DealChange,
    ExportError,
    Period,
    build_report,
    quarter_of,
)
from core.changes.store import SnapshotInfo, SnapshotStore

router = APIRouter(tags=["changes"])

ROOT = Path(__file__).resolve().parents[2]
MAX_BYTES = 10 * 1024 * 1024
MAX_PROBLEMS = 20

store = SnapshotStore(
    Path(os.environ.get("SNAPSHOT_DIR", ROOT / "data" / "snapshots")),
    sample_folder=ROOT / "dataset" / "sample_exports",
)


class Snapshot(BaseModel):
    id: str
    as_of: datetime
    imported_at: datetime
    rows: int
    sample: bool


class ImportResult(BaseModel):
    snapshot: Snapshot
    created: bool


class Side(BaseModel):
    owner: str
    currency: str
    amount: Optional[float]
    projected_close: Optional[date]
    stage: str
    outcome: str


class Change(BaseModel):
    opportunity_id: str
    account: str
    owner: str
    categories: list[str]
    period_effect: float
    before: Optional[Side]
    after: Optional[Side]
    evidence: list[str]
    question: Optional[str]
    win_chance: Optional[float] = Field(None, description="Only for deals still open")
    reasons: list[Reason] = []
    facts: dict[str, str | float | None] = Field({}, description="What the win model read")
    no_chance: Optional[str] = Field(None, description="Why an open deal has no win chance")


class BridgeRow(BaseModel):
    category: str
    deals: int
    added: float
    removed: float
    net: float


class CurrencyChanges(BaseModel):
    currency: str
    opening: float
    closing: float
    reconciled: bool
    bridge: list[BridgeRow]
    review: list[Change]
    largest: list[Change]
    changes: list[Change]
    data_gaps: dict[str, int]
    no_chances: Optional[str] = Field(None, description="Why none of these deals has one")


class ChangeReport(BaseModel):
    earlier: Snapshot
    later: Snapshot
    period_start: date
    period_end: date
    currencies: list[CurrencyChanges]
    verdicts: dict[str, bool]


class Verdict(BaseModel):
    earlier: str
    later: str
    opportunity_id: str
    worth_discussing: Optional[bool]


def _snapshot(info: SnapshotInfo) -> Snapshot:
    return Snapshot(**vars(info))


def _side(deal) -> Optional[Side]:
    return deal and Side(
        owner=deal.owner,
        currency=deal.currency,
        amount=deal.amount,
        projected_close=deal.projected_close,
        stage=deal.stage,
        outcome=deal.outcome,
    )


def _change(change: DealChange, scores: dict[str, Score]) -> Change:
    scored = scores.get(change.deal.opportunity_id, Score())
    return Change(
        opportunity_id=change.deal.opportunity_id,
        account=change.deal.account,
        owner=change.deal.owner,
        categories=[e.category for e in change.effects],
        period_effect=change.period_effect,
        before=_side(change.before),
        after=_side(change.after),
        evidence=change.evidence,
        question=change.question,
        win_chance=scored.chance,
        reasons=scored.reasons,
        facts=scored.facts,
        no_chance=scored.problem,
    )


@router.get("/snapshots", response_model=list[Snapshot])
def list_snapshots():
    """List imported exports, or the fictional samples if nothing is imported."""
    return [_snapshot(s) for s in store.snapshots()]


@router.post("/snapshots", response_model=ImportResult, status_code=201)
async def import_snapshot(request: Request, response: Response):
    """Import one CSV export as a text/csv body. Importing it again changes nothing."""
    if request.headers.get("content-type", "").split(";")[0].strip() != "text/csv":
        raise HTTPException(415, {"message": "Send the export as text/csv.", "problems": []})
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > MAX_BYTES:
            raise HTTPException(413, {"message": "The export is over 10 MB.", "problems": []})
    try:
        info, created = await run_in_threadpool(store.add, body.decode("utf-8"))
    except UnicodeDecodeError:
        raise HTTPException(422, {"message": "Save the export as UTF-8 CSV.", "problems": []})
    except ExportError as error:
        raise HTTPException(
            422,
            {
                "message": f"The export was not imported. Problems found: {len(error.problems)}.",
                "problems": error.problems[:MAX_PROBLEMS],
            },
        )
    if not created:
        response.status_code = 200
    return ImportResult(snapshot=_snapshot(info), created=created)


@router.get("/changes", response_model=ChangeReport)
def get_changes(
    earlier: Optional[str] = Query(None, description="Snapshot ID. Defaults to the second newest."),
    later: Optional[str] = Query(None, description="Snapshot ID. Defaults to the newest."),
    start: Optional[date] = Query(None, description="First day of the forecast period"),
    end: Optional[date] = Query(None, description="Last day of the forecast period"),
):
    """Compare two exports over a period. Defaults to the later export's calendar quarter."""
    snapshots = {s.id: s for s in store.snapshots()}
    if len(snapshots) < 2 and not (earlier and later):
        raise HTTPException(404, "Import two exports to compare them.")
    ids = list(snapshots)
    later = later or ids[-1]
    if later not in snapshots:
        raise HTTPException(404, "That export is not in the list.")
    if earlier is None:
        older = [i for i in ids if snapshots[i].as_of < snapshots[later].as_of]
        if not older:
            raise HTTPException(404, "Import an export with an earlier as-of date to compare.")
        earlier = older[-1]
    if earlier not in snapshots:
        raise HTTPException(404, "That export is not in the list.")
    if (start is None) != (end is None):
        raise HTTPException(422, "Give both a start and an end date, or neither.")

    before, after = store.load(earlier), store.load(later)
    try:
        period = Period(start, end) if start and end else quarter_of(after.as_of.date())
        reports = build_report(before, after, period)
    except ValueError as error:
        raise HTTPException(422, str(error))

    scores, no_chances = score(datasets.current(), after)
    return ChangeReport(
        earlier=_snapshot(snapshots[earlier]),
        later=_snapshot(snapshots[later]),
        period_start=period.start,
        period_end=period.end,
        currencies=[
            CurrencyChanges(
                currency=r.currency,
                opening=r.opening,
                closing=r.closing,
                reconciled=r.unreconciled == 0,
                bridge=[BridgeRow(**row) for row in r.bridge],
                review=[_change(c, scores) for c in r.review],
                largest=[_change(c, scores) for c in r.largest],
                changes=[_change(c, scores) for c in r.changes],
                data_gaps=r.data_gaps,
                no_chances=no_chances.get(r.currency),
            )
            for r in reports
        ],
        verdicts=store.verdicts(earlier, later),
    )


@router.put("/changes/verdict", response_model=dict[str, bool])
def set_verdict(verdict: Verdict):
    """Record whether a listed deal was worth discussing. Null clears the answer."""
    try:
        deals = store.load(verdict.earlier).deals | store.load(verdict.later).deals
    except KeyError:
        raise HTTPException(404, "That export is not in the list.")
    if verdict.opportunity_id not in deals:
        raise HTTPException(404, "That deal is in neither export.")
    return store.set_verdict(
        verdict.earlier, verdict.later, verdict.opportunity_id, verdict.worth_discussing
    )
