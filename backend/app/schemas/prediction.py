from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

ModelName = Literal["logistic", "svm", "random_forest"]

MIN_TEXT_LENGTH = 20
MAX_TEXT_LENGTH = 50_000


class PredictionRequest(BaseModel):
    text: str = Field(..., max_length=MAX_TEXT_LENGTH)
    model: ModelName = "logistic"

    @field_validator("text")
    @classmethod
    def text_long_enough(cls, value):
        value = value.strip()
        if len(value) < MIN_TEXT_LENGTH:
            raise ValueError(
                f"Text must be at least {MIN_TEXT_LENGTH} characters."
            )
        return value


class PredictionResponse(BaseModel):
    prediction: Literal["FAKE", "REAL"]
    confidence: float = Field(..., ge=0, le=1)
    model: str


class HistoryItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    article: str
    prediction: str
    confidence: float
    model: str | None
    created_at: datetime


class StatsResponse(BaseModel):
    total_predictions: int
    fake_count: int
    real_count: int
    avg_confidence: float


class ModelCount(BaseModel):
    model: str | None
    count: int
