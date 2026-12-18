
"""Prediction service for the UK used-car market."""

from functools import lru_cache

import joblib
import pandas as pd
from fastapi import HTTPException

from backend.app.core.config import settings
from backend.app.schemas.uk_prediction import (
    UKPredictionRequest,
    UKPredictionResponse,
)


@lru_cache(maxsize=1)
def load_uk_model():
    """Load and cache the trained UK prediction pipeline."""

    artifact_path = settings.resolved_model_artifact_path

    if not artifact_path.is_file():
        raise FileNotFoundError(
            f"UK model artifact not found: {artifact_path}"
        )

    return joblib.load(artifact_path)


def predict_uk_vehicle_price(
    request: UKPredictionRequest,
) -> UKPredictionResponse:
    """Generate a UK vehicle price prediction."""

    try:
        model = load_uk_model()

        # Preserve the exact feature names and order used during training.
        features = pd.DataFrame([{
            "brand": request.brand.strip(),
            "model": request.model.strip(),
            "transmission": request.transmission.strip(),
            "fuel_type": request.fuel_type.strip(),
            "vehicle_age": request.vehicle_age,
            "mileage": request.mileage,
            "engine_size": request.engine_size,
            "tax": request.tax,
            "mpg": request.mpg,
        }])

        prediction = float(model.predict(features)[0])

        if not pd.notna(prediction) or prediction < 0:
            raise ValueError("Model returned an invalid predicted price.")

        return UKPredictionResponse(
            predicted_price=round(prediction, 2)
        )

    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail="UK prediction model is unavailable.",
        ) from exc

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Unable to generate UK vehicle price prediction.",
        ) from exc
