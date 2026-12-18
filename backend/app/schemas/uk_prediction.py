
"""Request and response schemas for UK vehicle price predictions."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class UKPredictionRequest(BaseModel):
    """Input features required by the UK prediction model."""

    model_config = ConfigDict(extra="forbid")

    brand: str = Field(min_length=1, max_length=100)
    model: str = Field(min_length=1, max_length=100)

    transmission: str = Field(min_length=1, max_length=50)
    fuel_type: str = Field(min_length=1, max_length=50)

    # Historical reference: vehicle_age = 2020 - manufacture_year.
    # This must match the model's training definition.
    vehicle_age: int = Field(
        ge=0,
        le=100,
        description="Vehicle age relative to the dataset reference year 2020.",
    )

    mileage: float = Field(ge=0)
    engine_size: float = Field(ge=0)

    tax: float | None = Field(default=None, ge=0)
    mpg: float | None = Field(default=None, gt=0)


class UKPredictionResponse(BaseModel):
    """Predicted UK vehicle price."""

    market: Literal["UK"] = "UK"
    currency: Literal["GBP"] = "GBP"
    predicted_price: float = Field(ge=0)
    model_name: str = "Extra Trees Regressor"
