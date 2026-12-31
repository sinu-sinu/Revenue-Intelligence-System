"""API route modules."""

from .changes import router as changes_router
from .deals import router as deals_router
from .forecast import router as forecast_router
from .health import router as health_router

__all__ = ["changes_router", "deals_router", "forecast_router", "health_router"]
