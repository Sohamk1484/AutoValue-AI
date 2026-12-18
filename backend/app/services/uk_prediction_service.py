"""Prediction service for the UK used-car market."""

import hashlib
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

VERCEL_MODEL_PATH = Path(
    "/tmp/uk_extra_trees_pipeline_compressed.joblib"
)


def _calculate_sha256(file_path: Path) -> str:
    """Calculate the SHA-256 checksum of a model artifact."""

    digest = hashlib.sha256()

    with file_path.open("rb") as model_file:
        for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def _download_uk_model(destination: Path) -> Path:
    """Download and verify the compressed model artifact."""

    temporary_path = destination.with_suffix(
        destination.suffix + ".part"
    )

    destination.parent.mkdir(parents=True, exist_ok=True)

    try:
        request = urllib.request.Request(
            MODEL_URL,
            headers={"User-Agent": "AutoValue-AI"},
        )

        print("Downloading UK prediction model...", flush=True)

        with urllib.request.urlopen(request, timeout=180) as response:
            print(
                f"Model download HTTP status: {response.status}",
                flush=True,
            )

            with temporary_path.open("wb") as output_file:
                while True:
                    chunk = response.read(1024 * 1024)

                    if not chunk:
                        break

                    output_file.write(chunk)

        print(
            f"Downloaded model size: {temporary_path.stat().st_size} bytes",
            flush=True,
        )

        actual_checksum = _calculate_sha256(temporary_path)

        if actual_checksum != MODEL_SHA256:
            raise ValueError(
                "Downloaded model checksum verification failed."
            )

        os.replace(temporary_path, destination)

        print(
            "UK prediction model downloaded and verified.",
            flush=True,
        )

        return destination

    except Exception as exc:
        print(
            f"UK model download failed: {type(exc).__name__}: {exc}",
            flush=True,
        )
        traceback.print_exc()

        temporary_path.unlink(missing_ok=True)
        raise


@lru_cache(maxsize=1)
def load_uk_model():
    """Load and cache the trained UK prediction pipeline."""

    try:
        if os.getenv("VERCEL") == "1":
            artifact_path = VERCEL_MODEL_PATH

            if artifact_path.is_file():
                if _calculate_sha256(artifact_path) != MODEL_SHA256:
                    print(
                        "Existing model checksum is incorrect. Removing it.",
                        flush=True,
                    )
                    artifact_path.unlink()

            if not artifact_path.is_file():
                _download_uk_model(artifact_path)

        else:
            artifact_path = settings.resolved_model_artifact_path

            if not artifact_path.is_file():
                artifact_path = _download_uk_model(
                    VERCEL_MODEL_PATH
                )

        print(
            f"Loading UK prediction model from: {artifact_path}",
            flush=True,
        )

        model = joblib.load(artifact_path)

        print("UK prediction model loaded successfully.", flush=True)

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