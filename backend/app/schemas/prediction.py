from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

ModelName = Literal["logistic", "svm", "random_forest", "naive_bayes", "bilstm", "distilbert"]
Verdict = Literal["FAKE", "REAL"]
Source = Literal["predict", "compare"]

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


class ExplainRequest(PredictionRequest):
    top_n: int = Field(10, ge=1, le=30, description="Terms per direction")


class ExplanationTerm(BaseModel):
    term: str
    weight: float
    # FAKE/REAL for linear models, the BiLSTM and DistilBERT; None for Random Forest.
    direction: Literal["FAKE", "REAL"] | None


class Explanation(BaseModel):
    method: Literal["linear_contribution", "importance_weighted", "gradient_x_input"]
    directional: bool
    terms: list[ExplanationTerm]


class ModelResult(BaseModel):
    prediction: Verdict
    confidence: float = Field(..., ge=0, le=1)
    fake_probability: float = Field(..., ge=0, le=1)
    model: str
    # Text cleaning + model, in milliseconds.
    processing_ms: float


class TextProfile(BaseModel):
    """Whether the input reads like a news article (services/text_profile.py).
    The style models learned from news; on conversational text their verdict
    mostly measures informality."""

    kind: Literal["news", "conversational"]
    signals: list[Literal["first_person", "chat_words", "lowercase_starts", "personal_relations"]]


class PredictionResponse(ModelResult):
    explanation: Explanation | None = None
    text_profile: TextProfile


class FeatureWeight(BaseModel):
    term: str
    weight: float


class ModelFeatures(BaseModel):
    """What a model learned overall: its most heavily weighted terms."""

    model: str
    method: Literal["linear_contribution", "importance_weighted"]
    directional: bool
    fake_terms: list[FeatureWeight]  # linear models: strongest towards FAKE
    real_terms: list[FeatureWeight]  # linear models: strongest towards REAL (negative)
    terms: list[FeatureWeight]  # Random Forest: highest importance, no direction


class CompareResponse(BaseModel):
    comparison_id: str
    results: list[ModelResult]
    agreement: Literal["unanimous", "majority", "split"]
    consensus: Verdict | None
    fake_votes: int
    real_votes: int
    mean_fake_probability: float
    unavailable_models: list[str]
    text_profile: TextProfile


PREVIEW_LENGTH = 280


class HistoryItem(BaseModel):
    """A saved prediction in the history list; the article is shortened."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    preview: str
    article_length: int
    prediction: str
    confidence: float
    model: str | None
    processing_ms: float | None
    source: Source
    comparison_id: str | None
    created_at: datetime


class HistoryDetail(HistoryItem):
    article: str


class HistoryPage(BaseModel):
    items: list[HistoryItem]
    total: int
    page: int
    page_size: int
    pages: int


class StatsResponse(BaseModel):
    total_predictions: int
    fake_count: int
    real_count: int
    avg_confidence: float  # percentage, 0-100
    predict_count: int  # saved from the single-model form
    compare_count: int  # saved from the Compare page (one row per model)


class ModelCount(BaseModel):
    model: str | None
    count: int
