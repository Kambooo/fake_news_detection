import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from app.config import CORS_ORIGINS, LOG_LEVEL
from app.database import db
from app.database.db import migrate_db
from app.routes.analytics import router as analytics_router
from app.routes.claims import router as claims_router
from app.routes.prediction import router
from app.services import claims
from app.services.model_manager import LOAD_ERRORS, MODELS, OPTIONAL_MODELS, load_models

logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
)
logger = logging.getLogger("app")


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_models()
    logger.info("Models loaded: %s", sorted(MODELS) or "none")
    for name, error in LOAD_ERRORS.items():
        if name in OPTIONAL_MODELS:  # needs PyTorch and trained weights
            logger.info("Optional model %s not loaded: %s", name, error)
        else:
            logger.error("Model %s failed to load: %s", name, error)
    claims.load()
    claim_check = claims.status()
    if claim_check["available"]:
        logger.info("Claim check loaded: %s", claim_check["nli_model"])
    else:  # optional, like DistilBERT
        logger.info("Claim check not loaded: %s", claim_check["reason"])
    try:
        migrate_db()
        logger.info("Database schema is up to date")
    except SQLAlchemyError as exc:
        # Start anyway so /health can report it; DB routes will return 503.
        # Log the error type only: the message can contain the database URL.
        logger.error("Database migration failed (%s)", type(exc).__name__)
    yield


app = FastAPI(
    title="Fake News Detector API",
    version="1.2",
    description=(
        "Classifies news articles as FAKE or REAL with TF-IDF models (and a "
        "BiLSTM and DistilBERT when installed), explains the prediction and stores history "
        "in PostgreSQL. Predictions are statistical signals learned from the "
        "training data, not fact checks."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    # Path only: query strings can contain search text from articles.
    started = time.perf_counter()
    response = await call_next(request)
    logger.info(
        "%s %s -> %s (%.1f ms)",
        request.method,
        request.url.path,
        response.status_code,
        (time.perf_counter() - started) * 1000,
    )
    return response


@app.exception_handler(SQLAlchemyError)
async def database_error_handler(request: Request, exc: SQLAlchemyError):
    logger.exception("Database error on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={"detail": "Database unavailable. Please try again later."},
    )


@app.exception_handler(Exception)
async def unhandled_error_handler(request: Request, exc: Exception):
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "Internal server error."},
    )


app.include_router(router)
app.include_router(analytics_router)
app.include_router(claims_router)


@app.get("/", tags=["system"])
def root():
    return {"status": "running"}


def database_status():
    """"ok" if the database answers a SELECT 1, else "unavailable"."""
    try:
        with db.engine.connect() as connection:
            connection.execute(text("SELECT 1"))
    except SQLAlchemyError as exc:
        # The error type only: the message can contain the database URL.
        logger.warning("Health check: database unavailable (%s)", type(exc).__name__)
        return "unavailable"
    return "ok"


@app.get("/health", tags=["system"])
def health():
    # Always 200: the API itself is up (/explain needs no database), and a 503
    # here would make Docker mark it unhealthy while PostgreSQL is down.
    return {
        "models_loaded": sorted(MODELS),
        "model_errors": LOAD_ERRORS,
        # Under its own key: the claim check is not a classifier.
        "claim_check": claims.status(),
        "database": database_status(),
    }
