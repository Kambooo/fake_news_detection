from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

ModelName = Literal["logistic", "svm", "random_forest"]

MIN_TEXT_LENGTH = 20
MAX_TEXT_LENGTH = 50_000


def _strip_and_check_length(value):
    value = value.strip()
    if len(value) < MIN_TEXT_LENGTH:
        raise ValueError(f"Text must be at least {MIN_TEXT_LENGTH} characters.")
    return value


class ArticleText(BaseModel):
    text: str = Field(..., max_length=MAX_TEXT_LENGTH)

    @field_validator("text")
    @classmethod
    def text_long_enough(cls, value):
        return _strip_and_check_length(value)


class PredictionRequest(ArticleText):
    model: ModelName = "logistic"


class CompareRequest(ArticleText):
    pass


class ExplanationTerm(BaseModel):
    term: str
    weight: float
    # FAKE/REAL for linear models; None for Random Forest (no direction).
    direction: Literal["FAKE", "REAL"] | None


class Explanation(BaseModel):
    method: Literal["linear_contribution", "importance_weighted"]
    directional: bool
    terms: list[ExplanationTerm]


class ModelResult(BaseModel):
    prediction: Literal["FAKE", "REAL"]
    confidence: float = Field(..., ge=0, le=1)
    fake_probability: float = Field(..., ge=0, le=1)
    model: str


class PredictionResponse(ModelResult):
    explanation: Explanation | None = None


class CompareResponse(BaseModel):
    results: list[ModelResult]
    agreement: Literal["unanimous", "majority", "split"]
    consensus: Literal["FAKE", "REAL"] | None
    fake_votes: int
    real_votes: int
    mean_fake_probability: float
    unavailable_models: list[str]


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
