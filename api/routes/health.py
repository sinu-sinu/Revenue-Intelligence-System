"""Health check endpoint."""

from fastapi import APIRouter
from pydantic import BaseModel
from datetime import datetime

from app.services.data_loader import data_loader

router = APIRouter(prefix="/health", tags=["health"])


class DataStatusResponse(BaseModel):
    """State of the win model and its test deals."""
    state: str
    message: str
    source: str
    rows: int
    generated_at: datetime | None


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    timestamp: datetime
    version: str
    win_model: DataStatusResponse


@router.get("", response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint.

    Status covers the process only. win_model describes the model files.
    """
    return HealthResponse(
        status="healthy",
        timestamp=datetime.now(),
        version="2.0.0",
        win_model=DataStatusResponse(**vars(data_loader.status())),
    )
