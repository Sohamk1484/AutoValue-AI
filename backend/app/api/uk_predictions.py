
"""API endpoints for UK vehicle price predictions."""

from fastapi import APIRouter

from backend.app.schemas.uk_prediction import (
    UKPredictionRequest,
    UKPredictionResponse,
)
from backend.app.services.uk_prediction_service import (
    predict_uk_vehicle_price,
)


router = APIRouter(
    prefix="/api/v1/uk",
    tags=["UK Predictions"],
)


@router.post(
    "/predict",
    response_model=UKPredictionResponse,
    summary="Predict a UK used-car price",
)
def predict_uk_price(
    request: UKPredictionRequest,
) -> UKPredictionResponse:
    """Return a predicted UK vehicle price in GBP."""

    return predict_uk_vehicle_price(request)
