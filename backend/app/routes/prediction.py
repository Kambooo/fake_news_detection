import logging
import math
import uuid
from datetime import date
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.database.db import get_db
from app.database.models import SOURCE_COMPARE, SOURCE_PREDICT, Prediction
from app.routes.filters import date_range_filters
from app.schemas.prediction import (
    PREVIEW_LENGTH,
    CompareRequest,
    CompareResponse,
    ExplainRequest,
    HistoryDetail,
    HistoryPage,
    ModelCount,
    ModelFeatures,
    ModelName,
    PredictionRequest,
    PredictionResponse,
    Source,
    StatsResponse,
    Verdict,
)
from app.services.explainer import top_features
from app.services.model_manager import (
    LOAD_ERRORS,
    MODEL_NAMES,
    MODELS,
    ModelUnavailableError,
    get_model,
    read_cross_dataset,
    read_metrics,
    read_significance,
    read_truth_eval,
)
from app.services import text_profile
from app.services.predictor import EmptyTextError, compare_models, predict_news

logger = logging.getLogger(__name__)

router = APIRouter()

NOT_FOUND = {404: {"description": "No prediction with this id"}}


def _run(func_, *args):
    """Map service errors to HTTP errors."""
    try:
        return func_(*args)
    except EmptyTextError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except ModelUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        )


@router.post("/predict", response_model=PredictionResponse, tags=["predictions"])
def predict(request: PredictionRequest, db: Session = Depends(get_db)):
    """Classify one article with one model and save it to history."""
    result = _run(predict_news, request.text, request.model)

    db.add(Prediction(
        article=request.text,
        prediction=result["prediction"],
        confidence=result["confidence"],
        model=result["model"],
        processing_ms=result["processing_ms"],
        source=SOURCE_PREDICT,
    ))
    db.commit()
    logger.info(
        "predict model=%s verdict=%s confidence=%.3f ms=%.1f",
        result["model"], result["prediction"], result["confidence"], result["processing_ms"],
    )
    return {**result, "text_profile": text_profile.profile(request.text)}


@router.post("/compare", response_model=CompareResponse, tags=["predictions"])
def compare(request: CompareRequest, db: Session = Depends(get_db)):
    """Run every loaded model on one article.

    Each model's result is saved as its own history row with
    source="compare" and a shared comparison_id.
    """
    result = _run(compare_models, request.text)
    comparison_id = uuid.uuid4().hex

    db.add_all(
        Prediction(
            article=request.text,
            prediction=r["prediction"],
            confidence=r["confidence"],
            model=r["model"],
            processing_ms=r["processing_ms"],
            source=SOURCE_COMPARE,
            comparison_id=comparison_id,
        )
        for r in result["results"]
    )
    db.commit()
    logger.info(
        "compare id=%s agreement=%s consensus=%s",
        comparison_id, result["agreement"], result["consensus"],
    )
    return {"comparison_id": comparison_id, **result, "text_profile": text_profile.profile(request.text)}


@router.post("/explain", response_model=PredictionResponse, tags=["explainability"])
def explain_article(request: ExplainRequest):
    """Classify and explain one article without saving it to history."""
    result = _run(predict_news, request.text, request.model, True, request.top_n)
    return {**result, "text_profile": text_profile.profile(request.text)}


@router.get(
    "/models/{model_name}/features",
    response_model=ModelFeatures,
    tags=["explainability"],
)
def model_features(model_name: ModelName, top_n: int = Query(20, ge=1, le=100)):
    """The terms a model weights most overall (not tied to an article)."""
    pipeline = _run(get_model, model_name)
    features = top_features(pipeline, top_n)
    if features is None:
        raise HTTPException(status_code=404, detail="This model has no global term weights; explain an article instead.")
    return {"model": model_name, **features}


@router.get("/models", tags=["models"])
def list_models():
    """Real test-set metrics from ml_models/metrics.json plus load status,
    the cross-dataset experiment, the bootstrap/McNemar/calibration
    results (ml_models/significance.json) and the scores on LIAR's
    fact-checked statements (ml_models/truth_eval.json); each is None until
    it is run."""
    metrics = read_metrics()
    saved = (metrics or {}).get("models", {})

    return {
        "metrics_available": metrics is not None,
        "dataset": (metrics or {}).get("dataset"),
        "cross_dataset": read_cross_dataset(),
        "significance": read_significance(),
        "truth_eval": read_truth_eval(),
        "models": [
            {
                "key": name,
                "loaded": name in MODELS,
                "load_error": LOAD_ERRORS.get(name),
                "metrics": saved.get(name),
            }
            for name in MODEL_NAMES
        ],
    }


# --- History ------------------------------------------------------------------

def _history_item(row, full=False):
    article = row.article or ""
    item = {
        "id": row.id,
        "preview": article[:PREVIEW_LENGTH],
        "article_length": len(article),
        "prediction": row.prediction,
        "confidence": row.confidence,
        "model": row.model,
        "processing_ms": row.processing_ms,
        "source": row.source,
        "comparison_id": row.comparison_id,
        "created_at": row.created_at,
    }
    if full:
        item["article"] = article
    return item


def _escape_like(text):
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


@router.get("/history", response_model=HistoryPage, tags=["history"])
def get_history(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    q: str | None = Query(None, max_length=200, description="Search the article text"),
    prediction: Verdict | None = None,
    model: ModelName | None = None,
    source: Source | None = None,
    start: date | None = Query(None, description="First UTC day to include"),
    end: date | None = Query(None, description="Last UTC day to include"),
    sort: Literal["newest", "oldest"] = "newest",
    db: Session = Depends(get_db),
):
    """Saved predictions, filtered, sorted by date and paginated."""
    query = db.query(Prediction).filter(*date_range_filters(start, end))
    if q and q.strip():
        query = query.filter(
            Prediction.article.ilike(f"%{_escape_like(q.strip())}%", escape="\\")
        )
    if prediction:
        query = query.filter(Prediction.prediction == prediction)
    if model:
        query = query.filter(Prediction.model == model)
    if source:
        query = query.filter(Prediction.source == source)

    total = query.count()
    order = Prediction.created_at.desc() if sort == "newest" else Prediction.created_at.asc()
    tie = Prediction.id.desc() if sort == "newest" else Prediction.id.asc()
    rows = (
        query.order_by(order, tie)
        .offset((page - 1) * page_size)
        .limit(page_size)
        .all()
    )
    return {
        "items": [_history_item(row) for row in rows],
        "total": total,
        "page": page,
        "page_size": page_size,
        "pages": math.ceil(total / page_size),
    }


def _get_or_404(db, prediction_id):
    row = db.get(Prediction, prediction_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Prediction not found.")
    return row


@router.get(
    "/history/{prediction_id}",
    response_model=HistoryDetail,
    responses=NOT_FOUND,
    tags=["history"],
)
def get_history_item(prediction_id: int, db: Session = Depends(get_db)):
    """One saved prediction with the full article text."""
    return _history_item(_get_or_404(db, prediction_id), full=True)


@router.delete(
    "/history/{prediction_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    responses=NOT_FOUND,
    tags=["history"],
)
def delete_history_item(prediction_id: int, db: Session = Depends(get_db)):
    db.delete(_get_or_404(db, prediction_id))
    db.commit()
    logger.info("deleted prediction id=%s", prediction_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.delete("/history", tags=["history"])
def clear_history(db: Session = Depends(get_db)):
    """Delete every saved prediction."""
    deleted = db.query(Prediction).delete()
    db.commit()
    logger.info("cleared history: %s rows", deleted)
    return {"message": "History cleared", "deleted": deleted}


# --- Statistics -----------------------------------------------------------------

@router.get("/stats", response_model=StatsResponse, tags=["statistics"])
def get_stats(db: Session = Depends(get_db)):
    count = func.count(Prediction.id)
    total, fake_count, real_count, avg_confidence, compare_count = db.query(
        count,
        count.filter(Prediction.prediction == "FAKE"),
        count.filter(Prediction.prediction == "REAL"),
        func.avg(Prediction.confidence),
        count.filter(Prediction.source == SOURCE_COMPARE),
    ).one()

    return {
        "total_predictions": total,
        "fake_count": fake_count,
        "real_count": real_count,
        "avg_confidence": round(float(avg_confidence or 0) * 100, 2),
        "predict_count": total - compare_count,
        "compare_count": compare_count,
    }


@router.get("/model-stats", response_model=list[ModelCount], tags=["statistics"])
def model_stats(db: Session = Depends(get_db)):
    results = (
        db.query(Prediction.model, func.count(Prediction.id))
        .group_by(Prediction.model)
        .all()
    )
    return [{"model": model, "count": count} for model, count in results]
