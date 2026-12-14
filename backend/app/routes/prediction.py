from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.database.db import get_db
from app.database.models import Prediction
from app.schemas.prediction import (
    CompareRequest,
    CompareResponse,
    HistoryItem,
    ModelCount,
    PredictionRequest,
    PredictionResponse,
    StatsResponse,
)
from app.services.model_manager import (
    LOAD_ERRORS,
    MODEL_FILES,
    MODELS,
    ModelUnavailableError,
    read_cross_dataset,
    read_metrics,
)
from app.services.predictor import EmptyTextError, compare_models, predict_news

router = APIRouter()


@router.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest, db: Session = Depends(get_db)):
    try:
        result = predict_news(request.text, request.model)
    except EmptyTextError as exc:
        raise HTTPException(
            status_code=422, detail=str(exc)
        )
    except ModelUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        )

    db.add(Prediction(
        article=request.text,
        prediction=result["prediction"],
        confidence=result["confidence"],
        model=result["model"],
    ))
    db.commit()

    return result


@router.post("/compare", response_model=CompareResponse)
def compare(request: CompareRequest):
    """Run every loaded model on one article. Not saved to history."""
    try:
        return compare_models(request.text)
    except EmptyTextError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except ModelUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        )


@router.get("/models")
def list_models():
    """Real test-set metrics from ml_models/metrics.json plus load status."""
    metrics = read_metrics()
    saved = (metrics or {}).get("models", {})

    return {
        "metrics_available": metrics is not None,
        "dataset": (metrics or {}).get("dataset"),
        "cross_dataset": read_cross_dataset(),
        "models": [
            {
                "key": name,
                "loaded": name in MODELS,
                "load_error": LOAD_ERRORS.get(name),
                "metrics": saved.get(name),
            }
            for name in MODEL_FILES
        ],
    }


@router.get("/history", response_model=list[HistoryItem])
def get_history(limit: int = 100, db: Session = Depends(get_db)):
    limit = max(1, min(limit, 1000))
    return (
        db.query(Prediction)
        .order_by(Prediction.created_at.desc())
        .limit(limit)
        .all()
    )


@router.delete("/history")
def clear_history(db: Session = Depends(get_db)):
    deleted = db.query(Prediction).delete()
    db.commit()
    return {"message": "History cleared", "deleted": deleted}


@router.get("/stats", response_model=StatsResponse)
def get_stats(db: Session = Depends(get_db)):
    total, fake_count, real_count, avg_confidence = db.query(
        func.count(Prediction.id),
        func.count(Prediction.id).filter(Prediction.prediction == "FAKE"),
        func.count(Prediction.id).filter(Prediction.prediction == "REAL"),
        func.avg(Prediction.confidence),
    ).one()

    return {
        "total_predictions": total,
        "fake_count": fake_count,
        "real_count": real_count,
        "avg_confidence": round(float(avg_confidence or 0) * 100, 2),
    }


@router.get("/model-stats", response_model=list[ModelCount])
def model_stats(db: Session = Depends(get_db)):
    results = (
        db.query(Prediction.model, func.count(Prediction.id))
        .group_by(Prediction.model)
        .all()
    )
    return [{"model": model, "count": count} for model, count in results]
