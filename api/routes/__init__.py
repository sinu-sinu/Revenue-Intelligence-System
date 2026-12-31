"""API route modules."""

from .changes import router as changes_router
from .datasets import router as datasets_router
from .deals import router as deals_router
from .health import router as health_router
from .model import router as model_router

__all__ = [
    "changes_router",
    "datasets_router",
    "deals_router",
    "health_router",
    "model_router",
]
