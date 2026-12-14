from datetime import datetime

import pytest

from app.database.models import Prediction
from tests.conftest import FAKE_STYLE, REAL_STYLE

MODELS = ["logistic", "svm", "random_forest"]


def test_health_reports_all_models(client):
    body = client.get("/health").json()
    assert body["models_loaded"] == sorted(MODELS)
    assert body["model_errors"] == {}


# --- /predict -------------------------------------------------------------

@pytest.mark.parametrize("model", MODELS)
def test_predict_returns_calibrated_result_and_saves_it(client, model):
    response = client.post("/predict", json={"text": REAL_STYLE, "model": model})
    assert response.status_code == 200
    body = response.json()

    assert body["prediction"] in ("FAKE", "REAL")
    assert body["model"] == model
    assert 0.5 <= body["confidence"] <= 1
    expected = body["fake_probability"] if body["prediction"] == "FAKE" else 1 - body["fake_probability"]
    assert body["confidence"] == pytest.approx(expected, abs=1e-4)
    assert body["explanation"]["terms"]

    history = client.get("/history").json()
    assert len(history) == 1
    assert history[0]["model"] == model
    assert history[0]["prediction"] == body["prediction"]


def test_predict_defaults_to_logistic(client):
    assert client.post("/predict", json={"text": REAL_STYLE}).json()["model"] == "logistic"


@pytest.mark.parametrize(
    "payload",
    [
        {"text": "too short"},
        {"text": "x" * 50_001},
        {"text": REAL_STYLE, "model": "bert"},
        {"model": "svm"},
        {"text": "!!!! 1234 ???? .... ,,,, ;;;; ////"},  # nothing left after cleaning
    ],
)
def test_predict_rejects_bad_input(client, payload):
    assert client.post("/predict", json=payload).status_code == 422
    assert client.get("/history").json() == []


# --- /compare -------------------------------------------------------------

def test_compare_runs_every_model_and_is_not_saved(client):
    body = client.post("/compare", json={"text": FAKE_STYLE}).json()

    assert [r["model"] for r in body["results"]] == MODELS
    assert body["fake_votes"] + body["real_votes"] == 3
    expected_agreement = "unanimous" if 0 in (body["fake_votes"], body["real_votes"]) else "majority"
    assert body["agreement"] == expected_agreement
    assert body["consensus"] == ("FAKE" if body["fake_votes"] > body["real_votes"] else "REAL")
    assert body["unavailable_models"] == []
    assert client.get("/stats").json()["total_predictions"] == 0


def test_compare_rejects_short_text(client):
    assert client.post("/compare", json={"text": "short"}).status_code == 422


# --- /history, /stats, /model-stats ----------------------------------------

def _add(db, prediction, confidence, model, created_at):
    db.add(Prediction(
        article="Some article text for testing purposes.",
        prediction=prediction,
        confidence=confidence,
        model=model,
        created_at=datetime.fromisoformat(created_at),
    ))


@pytest.fixture
def seeded(db_session):
    rows = [
        ("FAKE", 0.95, "svm", "2026-12-01 10:00"),
        ("REAL", 0.55, "logistic", "2026-12-01 23:59"),
        ("FAKE", 0.72, "svm", "2026-12-03 00:00"),
        ("REAL", 0.88, "random_forest", "2026-12-05 12:00"),
        ("REAL", 0.61, "svm", "2026-12-05 13:00"),
    ]
    for row in rows:
        _add(db_session, *row)
    db_session.commit()
    return rows


def test_history_is_newest_first_and_limited(client, seeded):
    history = client.get("/history", params={"limit": 2}).json()
    assert [h["created_at"][:16] for h in history] == ["2026-12-05T13:00", "2026-12-05T12:00"]


def test_clear_history(client, seeded):
    assert client.delete("/history").json()["deleted"] == 5
    assert client.get("/history").json() == []


def test_stats(client, seeded):
    assert client.get("/stats").json() == {
        "total_predictions": 5,
        "fake_count": 2,
        "real_count": 3,
        "avg_confidence": pytest.approx(74.2),
    }


def test_model_stats(client, seeded):
    counts = {m["model"]: m["count"] for m in client.get("/model-stats").json()}
    assert counts == {"svm": 3, "logistic": 1, "random_forest": 1}


# --- /analytics -------------------------------------------------------------

def test_analytics_all_time(client, seeded):
    body = client.get("/analytics").json()
    assert body["summary"] == {
        "total": 5, "fake": 2, "real": 3, "fake_share": 0.4, "avg_confidence": 0.742,
    }
    # gaps are filled with zero days
    assert [(d["date"], d["fake"], d["real"]) for d in body["daily"]] == [
        ("2026-12-01", 1, 1),
        ("2026-12-02", 0, 0),
        ("2026-12-03", 1, 0),
        ("2026-12-04", 0, 0),
        ("2026-12-05", 0, 2),
    ]
    bands = {b["band"]: (b["fake"], b["real"]) for b in body["confidence_bands"]}
    assert bands == {
        "50-60%": (0, 1), "60-70%": (0, 1), "70-80%": (1, 0), "80-90%": (0, 1), "90-100%": (1, 0),
    }


def test_analytics_end_date_is_inclusive_utc_day(client, seeded):
    body = client.get("/analytics", params={"start": "2026-12-01", "end": "2026-12-01"}).json()
    assert body["summary"]["total"] == 2  # includes 23:59, excludes the next day's 00:00


def test_analytics_model_filter_and_padding(client, seeded):
    body = client.get(
        "/analytics", params={"model": "svm", "start": "2026-11-30", "end": "2026-12-06"}
    ).json()
    assert body["summary"]["total"] == 3
    assert len(body["daily"]) == 7
    assert [m["model"] for m in body["per_model"]] == ["svm"]


def test_analytics_empty_period(client, seeded):
    body = client.get("/analytics", params={"start": "2020-01-01", "end": "2020-01-02"}).json()
    assert body["summary"]["total"] == 0
    assert body["summary"]["avg_confidence"] is None


@pytest.mark.parametrize(
    "params",
    [{"start": "2026-12-05", "end": "2026-12-01"}, {"model": "bert"}, {"start": "not-a-date"}],
)
def test_analytics_rejects_bad_filters(client, params):
    assert client.get("/analytics", params=params).status_code == 422


# --- /models ----------------------------------------------------------------

def test_models_endpoint_serves_metrics(client):
    body = client.get("/models").json()
    assert body["metrics_available"] is True
    assert [m["key"] for m in body["models"]] == MODELS
    for model in body["models"]:
        assert model["loaded"] is True
        metrics = model["metrics"]
        assert 0 < metrics["accuracy"] <= 1
        assert len(metrics["confusion_matrix"]) == 2


# --- CORS -------------------------------------------------------------------

def test_cors_allows_configured_origin_only(client):
    preflight = {"Access-Control-Request-Method": "POST"}
    ok = client.options("/predict", headers={"Origin": "http://localhost:5173", **preflight})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:5173"
    other = client.options("/predict", headers={"Origin": "http://evil.example", **preflight})
    assert "access-control-allow-origin" not in other.headers
