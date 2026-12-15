"""Filterable prediction analytics.

Only portable SQL (no date_trunc/floor) so it runs on PostgreSQL and SQLite.
created_at is stored as naive UTC, so date filters and daily buckets are UTC.
"""

from datetime import date, datetime, time, timedelta

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import case, func
from sqlalchemy.orm import Session

from app.database.db import get_db
from app.database.models import Prediction
from app.schemas.analytics import AnalyticsResponse
from app.schemas.prediction import ModelName, Source

router = APIRouter()

MAX_DAILY_POINTS = 731  # ~2 years; longer ranges are not gap-filled

# (upper bound, label). Confidence is the probability of the predicted
# label, so it is always >= 0.5.
CONFIDENCE_BANDS = [
    (0.6, "50-60%"),
    (0.7, "60-70%"),
    (0.8, "70-80%"),
    (0.9, "80-90%"),
    (None, "90-100%"),
]


def _to_date(value):
    # PostgreSQL returns a date, SQLite a "YYYY-MM-DD" string.
    return value if isinstance(value, date) else date.fromisoformat(str(value)[:10])


def _share(part, total):
    return round(part / total, 4) if total else 0.0


def _avg(value):
    return round(float(value), 4) if value is not None else None


@router.get("/analytics", response_model=AnalyticsResponse, tags=["statistics"])
def analytics(
    start: date | None = None,
    end: date | None = None,
    model: ModelName | None = None,
    source: Source | None = None,
    db: Session = Depends(get_db),
):
    if start and end and start > end:
        raise HTTPException(status_code=422, detail="start must not be after end.")

    filters = []
    if start:
        filters.append(Prediction.created_at >= datetime.combine(start, time.min))
    if end:
        filters.append(
            Prediction.created_at < datetime.combine(end + timedelta(days=1), time.min)
        )
    if model:
        filters.append(Prediction.model == model)
    if source:
        filters.append(Prediction.source == source)

    is_fake = case((Prediction.prediction == "FAKE", 1), else_=0)
    is_real = case((Prediction.prediction == "REAL", 1), else_=0)

    # Summary
    total, fake, real, avg_conf = (
        db.query(
            func.count(Prediction.id),
            func.coalesce(func.sum(is_fake), 0),
            func.coalesce(func.sum(is_real), 0),
            func.avg(Prediction.confidence),
        )
        .filter(*filters)
        .one()
    )

    # Daily counts, gap-filled
    day = func.date(Prediction.created_at)
    rows = (
        db.query(day, func.sum(is_fake), func.sum(is_real))
        .filter(*filters)
        .group_by(day)
        .all()
    )
    by_day = {_to_date(d): (int(f), int(r)) for d, f, r in rows}

    daily = []
    if by_day or (start and end):
        first = start or min(by_day)
        last = end or max(by_day)
        if (last - first).days < MAX_DAILY_POINTS:
            current = first
            while current <= last:
                f, r = by_day.get(current, (0, 0))
                daily.append({"date": current, "fake": f, "real": r})
                current += timedelta(days=1)
        else:
            daily = [
                {"date": d, "fake": f, "real": r} for d, (f, r) in sorted(by_day.items())
            ]

    # Per model
    per_model = [
        {
            "model": m,
            "total": int(t),
            "fake": int(f),
            "real": int(t) - int(f),
            "fake_share": _share(int(f), int(t)),
            "avg_confidence": _avg(a),
        }
        for m, t, f, a in (
            db.query(
                Prediction.model,
                func.count(Prediction.id),
                func.sum(is_fake),
                func.avg(Prediction.confidence),
            )
            .filter(*filters)
            .group_by(Prediction.model)
            .order_by(Prediction.model)
            .all()
        )
    ]

    # Confidence bands
    band = case(
        *[(Prediction.confidence < upper, label) for upper, label in CONFIDENCE_BANDS[:-1]],
        else_=CONFIDENCE_BANDS[-1][1],
    )
    band_counts = {
        label: (int(f), int(r))
        for label, f, r in (
            db.query(band, func.sum(is_fake), func.sum(is_real))
            .filter(*filters)
            .group_by(band)
            .all()
        )
    }
    confidence_bands = [
        {"band": label, "fake": band_counts.get(label, (0, 0))[0],
         "real": band_counts.get(label, (0, 0))[1]}
        for _, label in CONFIDENCE_BANDS
    ]

    total = int(total)
    return {
        "start": start,
        "end": end,
        "model": model,
        "source": source,
        "summary": {
            "total": total,
            "fake": int(fake),
            "real": int(real),
            "fake_share": _share(int(fake), total),
            "avg_confidence": _avg(avg_conf),
        },
        "daily": daily,
        "per_model": per_model,
        "confidence_bands": confidence_bands,
    }
