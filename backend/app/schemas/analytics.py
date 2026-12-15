from datetime import date

from pydantic import BaseModel


class AnalyticsSummary(BaseModel):
    total: int
    fake: int
    real: int
    fake_share: float  # 0-1
    avg_confidence: float | None  # 0-1, None when there are no predictions
    predict_count: int  # saved from /predict
    compare_count: int  # saved from /compare (one row per model)


class DailyCount(BaseModel):
    date: date
    fake: int
    real: int


class ModelBreakdown(BaseModel):
    model: str | None
    total: int
    fake: int
    real: int
    fake_share: float
    avg_confidence: float | None


class ConfidenceBand(BaseModel):
    band: str  # e.g. "50-60%"
    fake: int
    real: int


class AnalyticsResponse(BaseModel):
    start: date | None
    end: date | None
    model: str | None
    source: str | None
    summary: AnalyticsSummary
    daily: list[DailyCount]
    per_model: list[ModelBreakdown]
    confidence_bands: list[ConfidenceBand]
