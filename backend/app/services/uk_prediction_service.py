"""Prediction service for the UK used-car market."""

import hashlib
import io
import os
import traceback
import urllib.request
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from fastapi import HTTPException

from backend.app.core.config import settings
from backend.app.schemas.uk_prediction import (
    UKPredictionRequest,
    UKPredictionResponse,
)


MODEL_URL = (
    "https://github.com/Sohamk1484/AutoValue-AI/releases/download/"
    "v1.0.0-model/uk_extra_trees_pipeline_compressed.joblib"
)

MODEL_SHA256 = (
    "dd946cb62fbf5b6f7795e99b1fa05cc7a0af1d4796cce020d1d8994b3aa2aac2"
)


def _download_uk_model() -> io.BytesIO:
    """Download and verify the compressed model directly into memory."""

    model_buffer = io.BytesIO()
    digest = hashlib.sha256()

    try:
        request = urllib.request.Request(
            MODEL_URL,
            headers={"User-Agent": "AutoValue-AI"},
        )

        print("Downloading UK prediction model into memory...", flush=True)

        with urllib.request.urlopen(request, timeout=180) as response:
            print(
                f"Model download HTTP status: {response.status}",
                flush=True,
            )

            total_bytes = 0

            while True:
                chunk = response.read(1024 * 1024)

                if not chunk:
                    break

                model_buffer.write(chunk)
                digest.update(chunk)
                total_bytes += len(chunk)

        actual_checksum = digest.hexdigest()

        print(
            f"Downloaded model size: {total_bytes} bytes",
            flush=True,
        )

        if actual_checksum != MODEL_SHA256:
            raise ValueError(
                "Downloaded model checksum verification failed."
            )

        print(
            "UK prediction model checksum verified.",
            flush=True,
        )

        model_buffer.seek(0)
        return model_buffer

    except Exception as exc:
        print(
            f"UK model download failed: {type(exc).__name__}: {exc}",
            flush=True,
        )
        traceback.print_exc()
        model_buffer.close()
        raise


@lru_cache(maxsize=1)
def load_uk_model():
    """Load and cache the trained UK prediction pipeline."""

    model_buffer = None

    try:
        if os.getenv("VERCEL") == "1":
            model_buffer = _download_uk_model()

            print(
                "Loading UK prediction model from memory...",
                flush=True,
            )

            model = joblib.load(model_buffer)

        else:
            artifact_path = settings.resolved_model_artifact_path

            if artifact_path.is_file():
                print(
                    f"Loading UK prediction model from: {artifact_path}",
                    flush=True,
                )

                model = joblib.load(artifact_path)

            else:
                model_buffer = _download_uk_model()

                print(
                    "Loading UK prediction model from memory...",
                    flush=True,
                )

                model = joblib.load(model_buffer)

        print(
            "UK prediction model loaded successfully.",
            flush=True,
        )

        return model

    except Exception as exc:
        print(
            f"UK model loading failed: {type(exc).__name__}: {exc}",
            flush=True,
        )
        traceback.print_exc()

        raise FileNotFoundError(
            "Unable to download or load the UK prediction model."
        ) from exc

    finally:
        if model_buffer is not None:
            model_buffer.close()


def predict_uk_vehicle_price(
    request: UKPredictionRequest,
) -> UKPredictionResponse:
    """Generate a UK vehicle price prediction."""

    try:
        model = load_uk_model()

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
            raise ValueError(
                "Model returned an invalid predicted price."
            )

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