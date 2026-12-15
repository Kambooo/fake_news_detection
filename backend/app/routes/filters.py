"""Query filters shared by /history and /analytics.

created_at is stored as naive UTC, so a date range covers whole UTC days and
the end date is inclusive.
"""

from datetime import datetime, time, timedelta

from fastapi import HTTPException

from app.database.models import Prediction


def date_range_filters(start, end):
    """SQLAlchemy conditions for start <= created_at < end + 1 day; 422 if start > end."""
    if start and end and start > end:
        raise HTTPException(status_code=422, detail="start must not be after end.")
    filters = []
    if start:
        filters.append(Prediction.created_at >= datetime.combine(start, time.min))
    if end:
        filters.append(
            Prediction.created_at < datetime.combine(end + timedelta(days=1), time.min)
        )
    return filters
