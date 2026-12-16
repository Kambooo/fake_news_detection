from datetime import UTC, datetime

from sqlalchemy import JSON, Column, DateTime, Float, Integer, String, Text
from sqlalchemy.orm import declarative_base

Base = declarative_base()

# Where a prediction came from: the single-model form or the Compare page.
SOURCE_PREDICT = "predict"
SOURCE_COMPARE = "compare"


def _utcnow():
    # Stored as naive UTC; the API and analytics treat it as UTC.
    return datetime.now(UTC).replace(tzinfo=None)


class Prediction(Base):
    """One model's verdict on one article.

    Schema changes go through Alembic (backend/migrations), not create_all.
    """

    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, index=True)
    article = Column(Text)
    prediction = Column(String)
    confidence = Column(Float)
    model = Column(String)
    # Model time (cleaning + vectorising + classifying), in milliseconds.
    # NULL for rows saved before it was recorded.
    processing_ms = Column(Float, nullable=True)
    source = Column(
        String(16), nullable=False, default=SOURCE_PREDICT, server_default=SOURCE_PREDICT
    )
    # Shared by the rows saved from one /compare call.
    comparison_id = Column(String(32), nullable=True, index=True)
    created_at = Column(DateTime, default=_utcnow, index=True)


class ClaimCheck(Base):
    """One run of the claim check (POST /verify-claims) on one article.

    Kept apart from predictions: the claim check never writes FAKE/REAL.
    """

    __tablename__ = "claim_checks"

    id = Column(Integer, primary_key=True, index=True)
    created_at = Column(DateTime, default=_utcnow, index=True)
    article = Column(Text, nullable=False)
    # The whole response: claims, evidence, summary, warnings, versions.
    results = Column(JSON, nullable=False)
    claims_checked = Column(Integer, nullable=False)
    supported = Column(Integer, nullable=False)
    contradicted = Column(Integer, nullable=False)
    not_enough_evidence = Column(Integer, nullable=False)
    processing_ms = Column(Float, nullable=False)
    nli_model = Column(String(200), nullable=True)
