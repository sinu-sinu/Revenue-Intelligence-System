"""
FastAPI application for Revenue Intelligence System.

Provides REST API endpoints for the Vue.js frontend.
Run with: uvicorn api.main:app --reload --port 8000
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import changes_router, deals_router, health_router, model_router
from app.services.data_loader import data_loader

logger = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Check the model files once at startup. A problem is reported, not fatal."""
    status = data_loader.status()
    log = logger.info if status.state == "ok" else logger.warning
    log("Win model is %s: %s", status.state, status.message)
    yield


# Create FastAPI app
app = FastAPI(
    title="Revenue Intelligence API",
    description="""
    REST API for the Revenue Intelligence System.

    - **Changes**: Import dated pipeline exports and reconcile what moved between them
    - **Deals** and **Model**: Win chances from a model trained on a public sample of deals
    - **Health**: Process status and state of the model files
    """,
    version="2.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# Configure CORS for Vue.js development server
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",      # Vue dev server
        "http://localhost:5173",      # Vite dev server
        "http://127.0.0.1:3000",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(health_router, prefix="/api")
app.include_router(changes_router, prefix="/api")
app.include_router(deals_router, prefix="/api")
app.include_router(model_router, prefix="/api")


@app.get("/")
async def root():
    """Root endpoint with API info."""
    return {
        "name": "Revenue Intelligence API",
        "version": "2.0.0",
        "docs": "/docs",
        "endpoints": {
            "health": "/api/health",
            "changes": "/api/changes",
            "deals": "/api/deals",
            "model": "/api/model",
        },
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
