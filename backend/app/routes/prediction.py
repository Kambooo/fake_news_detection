from fastapi import APIRouter
from sqlalchemy import func

from app.schemas.prediction import (
    PredictionRequest,
    PredictionResponse
)

from app.services.predictor import (
    predict_news
)

from app.database.db import SessionLocal
from app.database.models import Prediction

router = APIRouter()


@router.post(
    "/predict",
    response_model=PredictionResponse
)
def predict(
        request: PredictionRequest
):
    return predict_news(
        request.text,
        request.model
    )

@router.get("/history")
def get_history():

    db = SessionLocal()

    records = db.query(
        Prediction
    ).order_by(
        Prediction.created_at.desc()
    ).all()

    result = []

    for record in records:

        result.append({
            "id": record.id,
            "article": record.article,
            "prediction": record.prediction,
            "confidence": record.confidence,
            "created_at": record.created_at
        })

    db.close()

    return result

@router.get("/stats")
def get_stats():

    db = SessionLocal()

    total_predictions = db.query(
        Prediction
    ).count()

    fake_count = db.query(
        Prediction
    ).filter(
        Prediction.prediction == "FAKE"
    ).count()

    real_count = db.query(
        Prediction
    ).filter(
        Prediction.prediction == "REAL"
    ).count()

    avg_confidence = (
        db.query(
            func.avg(
                Prediction.confidence
            )
        ).scalar()
    )

    db.close()

    return {
        "total_predictions": total_predictions,
        "fake_count": fake_count,
        "real_count": real_count,
        "avg_confidence": round(
            float(avg_confidence or 0) * 100,
            2
        )
    }

from app.database.db import SessionLocal
from app.database.models import Prediction

@router.delete("/history")
def clear_history():

    db = SessionLocal()

    deleted = db.query(Prediction).delete()

    db.commit()
    db.close()

    return {
        "message": "History cleared"
    }

@router.get("/model-stats")
def model_stats():

    db = SessionLocal()

    results = (
        db.query(
            Prediction.model,
            func.count(Prediction.id)
        )
        .group_by(
            Prediction.model
        )
        .all()
    )

    db.close()

    return [
        {
            "model": model,
            "count": count
        }
        for model, count in results
    ]