"""Choose which closed deals the win model learns from, or upload your own."""

from fastapi import APIRouter, HTTPException, Request
from starlette.concurrency import run_in_threadpool

from api.schemas.deal import (
    Activate,
    DatasetSummary,
    Inspection,
    LearnRequest,
    LearnResult,
    Rename,
)
from app.services.dataset_store import SAMPLE, datasets
from models.training.dataset_trainer import TrainingError
from models.training.deal_file import Choices

router = APIRouter(prefix="/datasets", tags=["datasets"])

MAX_BYTES = 50 * 1024 * 1024
GONE = "That dataset is not in the list."


def _summary(dataset_id: str, active: str) -> DatasetSummary:
    data = datasets.get(dataset_id)
    status = data.status()
    basics = {"id": dataset_id, "sample": dataset_id == SAMPLE, "active": dataset_id == active}
    if status.state != "ok":
        return DatasetSummary(name=dataset_id, problem=status.message, **basics)
    details = data.model.details
    return DatasetSummary(
        name=details["name"],
        trained_at=details["trained_at"],
        closed_deals=sum(details["deals"].values()),
        facts=[f["label"] for f in details["fields"]],
        top_tenth_win_rate=details["metrics"]["model"]["top_tenth_win_rate"],
        test_win_rate=details["metrics"]["test_win_rate"],
        **basics,
    )


@router.get("", response_model=list[DatasetSummary])
def list_datasets():
    """IBM's sample first, then uploaded datasets, oldest first."""
    active = datasets.active()
    return [_summary(i, active) for i in datasets.ids()]


@router.post("/inspect", response_model=Inspection)
async def inspect_file(request: Request):
    """Read a CSV of closed deals and guess what each column is. Nothing is learned yet."""
    if request.headers.get("content-type", "").split(";")[0].strip() != "text/csv":
        raise HTTPException(415, "Send the file as text/csv.")
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > MAX_BYTES:
            raise HTTPException(413, "The file is over 50 MB.")
    try:
        return await run_in_threadpool(datasets.add_draft, body.decode("utf-8"))
    except UnicodeDecodeError:
        raise HTTPException(422, "Save the file as UTF-8 CSV.")
    except TrainingError as error:
        raise HTTPException(422, str(error))


@router.post("", response_model=LearnResult)
def learn(request: LearnRequest):
    """Train and test on an uploaded file, and use it if it beats the simple methods."""
    if not datasets.training.acquire(blocking=False):
        raise HTTPException(409, "Another file is being learned from. Try again in a minute.")
    try:
        choices = request.model_dump(exclude={"draft"})
        return datasets.learn(request.draft, Choices(**choices))
    except KeyError:
        raise HTTPException(404, "The uploaded file is gone. Choose it again.")
    except TrainingError as error:
        raise HTTPException(422, str(error))
    finally:
        datasets.training.release()


@router.delete("/draft", status_code=204)
def discard_draft():
    """Delete an uploaded file without learning from it."""
    datasets.clear_drafts()


@router.put("/active", response_model=list[DatasetSummary])
def activate(choice: Activate):
    try:
        datasets.activate(choice.id)
    except KeyError:
        raise HTTPException(404, GONE)
    return list_datasets()


@router.patch("/{dataset_id}", response_model=list[DatasetSummary])
def rename(dataset_id: str, new: Rename):
    try:
        datasets.rename(dataset_id, new.name.strip())
    except KeyError:
        raise HTTPException(404, GONE)
    except ValueError as error:
        raise HTTPException(422, str(error))
    return list_datasets()


@router.delete("/{dataset_id}", response_model=list[DatasetSummary])
def delete(dataset_id: str):
    """Delete an uploaded dataset. If it was in use, the app goes back to IBM's sample."""
    try:
        datasets.delete(dataset_id)
    except KeyError:
        raise HTTPException(404, GONE)
    except ValueError as error:
        raise HTTPException(422, str(error))
    return list_datasets()
