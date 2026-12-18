
"""Main entry point for the AutoValue AI backend."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.uk_predictions import router as uk_predictions_router
from backend.app.core.config import settings


app = FastAPI(
    title=settings.app_name,
    description=(
        "Multi-market used-car price prediction "
        "and market intelligence API."
    ),
    version="0.1.0",
    debug=settings.debug,
)

# Allow requests from configured frontend origins.
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register market-specific API routes.
app.include_router(uk_predictions_router)


@app.get("/")
def root():
    """Return basic API information."""
    return {
        "application": settings.app_name,
        "message": "Backend is running.",
        "version": "0.1.0",
    }


@app.get("/health")
def health_check():
    """Check whether the backend is operational."""
    return {
        "status": "healthy",
        "application": settings.app_name,
    }
