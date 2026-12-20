import json
import re
import tempfile
from datetime import datetime
from pathlib import Path

import pytest

from app.database.models import Prediction
from tests.conftest import (
    CLASSICAL_MODELS,
    FAKE_STYLE,
    REAL_STYLE,
    SERVED_MODELS,
    UNAVAILABLE_MODELS,
)

MODELS = SERVED_MODELS


def test_health_reports_all_models(client):
    body = client.get("/health").json()
    assert body["models_loaded"] == sorted(MODELS)
    assert set(body["model_errors"]) == set(UNAVAILABLE_MODELS)
    assert body["database"] == "ok"


def test_health_reports_a_missing_database_without_failing(client, monkeypatch):
    from sqlalchemy import create_engine

    from app.database import db

    # A directory cannot be opened as an SQLite file, so connecting fails.
    monkeypatch.setattr(db, "engine", create_engine(f"sqlite:///{Path(tempfile.mkdtemp()).as_posix()}"))
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["database"] == "unavailable"
    assert response.json()["models_loaded"] == sorted(MODELS)


@pytest.mark.parametrize("model", UNAVAILABLE_MODELS)  # none when both are installed
def test_unavailable_optional_model_returns_503(client, model):
    response = client.post("/predict", json={"text": REAL_STYLE, "model": model})
    assert response.status_code == 503
    assert model in response.json()["detail"]
    assert client.get("/history").json()["total"] == 0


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
    assert body["processing_ms"] > 0

    history = client.get("/history").json()
    assert history["total"] == 1
    saved = history["items"][0]
    assert saved["model"] == model
    assert saved["prediction"] == body["prediction"]
    assert saved["source"] == "predict"
    assert saved["comparison_id"] is None
    assert saved["processing_ms"] == pytest.approx(body["processing_ms"])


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
    assert client.get("/history").json()["total"] == 0


# --- /compare -------------------------------------------------------------

def test_compare_runs_every_model_and_saves_each_result(client):
    body = client.post("/compare", json={"text": FAKE_STYLE}).json()

    assert [r["model"] for r in body["results"]] == MODELS
    fake, real = body["fake_votes"], body["real_votes"]
    assert fake + real == len(MODELS)
    if 0 in (fake, real):
        assert body["agreement"] == "unanimous"
    elif fake == real:
        assert body["agreement"] == "split"
    else:
        assert body["agreement"] == "majority"
    assert body["consensus"] == ("FAKE" if fake > real else "REAL" if real > fake else None)
    assert body["unavailable_models"] == UNAVAILABLE_MODELS
    assert all(r["processing_ms"] > 0 for r in body["results"])

    saved = client.get("/history", params={"source": "compare"}).json()["items"]
    assert sorted(i["model"] for i in saved) == sorted(MODELS)
    assert {i["comparison_id"] for i in saved} == {body["comparison_id"]}
    by_model = {r["model"]: r["prediction"] for r in body["results"]}
    assert all(i["prediction"] == by_model[i["model"]] for i in saved)

    stats = client.get("/stats").json()
    assert (stats["predict_count"], stats["compare_count"]) == (0, len(MODELS))


def test_compare_rejects_short_text(client):
    assert client.post("/compare", json={"text": "short"}).status_code == 422


# --- /history, /stats, /model-stats ----------------------------------------

def _add(db, prediction, confidence, model, created_at, article, source="predict"):
    db.add(Prediction(
        article=article,
        prediction=prediction,
        confidence=confidence,
        model=model,
        created_at=datetime.fromisoformat(created_at),
        source=source,
    ))


@pytest.fixture
def seeded(db_session):
    rows = [
        ("FAKE", 0.95, "svm", "2026-12-01 10:00", "Senate passes the budget bill."),
        ("REAL", 0.55, "logistic", "2026-12-01 23:59", "Storm hits the coast; 100% of homes lost power."),
        ("FAKE", 0.72, "svm", "2026-12-03 00:00", "Celebrity secret revealed by insiders."),
        ("REAL", 0.88, "random_forest", "2026-12-05 12:00", "Central bank holds rates steady.", "compare"),
        ("REAL", 0.61, "svm", "2026-12-05 13:00", "x" * 1000, "compare"),
    ]
    for row in rows:
        _add(db_session, *row)
    db_session.commit()
    return rows


def _history(client, **params):
    response = client.get("/history", params=params)
    assert response.status_code == 200
    return response.json()


def test_history_is_newest_first_and_paginated(client, seeded):
    first = _history(client, page_size=2)
    assert (first["total"], first["page"], first["pages"]) == (5, 1, 3)
    assert [h["created_at"][:16] for h in first["items"]] == ["2026-12-05T13:00", "2026-12-05T12:00"]
    last = _history(client, page_size=2, page=3)
    assert [h["created_at"][:16] for h in last["items"]] == ["2026-12-01T10:00"]
    assert _history(client, page_size=2, page=4)["items"] == []


def test_history_sort_oldest(client, seeded):
    items = _history(client, sort="oldest")["items"]
    assert items[0]["created_at"][:16] == "2026-12-01T10:00"


def test_history_preview_is_shortened(client, seeded):
    long_item = _history(client, page_size=1)["items"][0]
    assert long_item["article_length"] == 1000
    assert len(long_item["preview"]) == 280
    assert "article" not in long_item


@pytest.mark.parametrize(
    "params, expected",
    [
        ({"q": "BUDGET"}, 1),            # case-insensitive
        ({"q": "100%"}, 1),              # % is matched literally, not as a wildcard
        ({"q": "_"}, 0),                 # so is _
        ({"q": "nothing like this"}, 0),
        ({"prediction": "FAKE"}, 2),
        ({"model": "svm"}, 3),
        ({"model": "svm", "prediction": "REAL"}, 1),
        ({"source": "compare"}, 2),
        ({"source": "predict"}, 3),
        ({"start": "2026-12-01", "end": "2026-12-01"}, 2),  # end day inclusive, UTC
        ({"start": "2026-12-03"}, 3),
        ({"end": "2026-12-02"}, 2),
        ({"start": "2026-12-01", "end": "2026-12-03", "model": "svm"}, 2),
        ({"start": "2020-01-01", "end": "2020-01-02"}, 0),
    ],
)
def test_history_filters(client, seeded, params, expected):
    assert _history(client, **params)["total"] == expected


@pytest.mark.parametrize(
    "params",
    [{"page": 0}, {"page_size": 101}, {"prediction": "MAYBE"}, {"model": "bert"},
     {"source": "x"}, {"sort": "random"}, {"q": "a" * 201}, {"start": "not-a-date"},
     {"start": "2026-12-05", "end": "2026-12-01"}],
)
def test_history_rejects_bad_params(client, params):
    assert client.get("/history", params=params).status_code == 422


def test_history_detail_and_delete_one(client, seeded):
    item = _history(client, q="Celebrity")["items"][0]

    detail = client.get(f"/history/{item['id']}").json()
    assert detail["article"] == "Celebrity secret revealed by insiders."
    assert detail["model"] == "svm"

    assert client.delete(f"/history/{item['id']}").status_code == 204
    assert client.get(f"/history/{item['id']}").status_code == 404
    assert client.delete(f"/history/{item['id']}").status_code == 404
    assert _history(client)["total"] == 4


def test_clear_history(client, seeded):
    assert client.delete("/history").json()["deleted"] == 5
    assert _history(client)["total"] == 0


def test_stats(client, seeded):
    assert client.get("/stats").json() == {
        "total_predictions": 5,
        "fake_count": 2,
        "real_count": 3,
        "avg_confidence": pytest.approx(74.2),
        "predict_count": 3,
        "compare_count": 2,
    }


def test_model_stats(client, seeded):
    counts = {m["model"]: m["count"] for m in client.get("/model-stats").json()}
    assert counts == {"svm": 3, "logistic": 1, "random_forest": 1}


# --- /analytics -------------------------------------------------------------

def test_analytics_all_time(client, seeded):
    body = client.get("/analytics").json()
    assert body["summary"] == {
        "total": 5, "fake": 2, "real": 3, "fake_share": 0.4, "avg_confidence": 0.742,
        "predict_count": 3, "compare_count": 2,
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


def test_analytics_source_filter(client, seeded):
    body = client.get("/analytics", params={"source": "compare"}).json()
    assert body["source"] == "compare"
    assert body["summary"]["total"] == 2
    assert (body["summary"]["predict_count"], body["summary"]["compare_count"]) == (0, 2)


def test_analytics_empty_period(client, seeded):
    body = client.get("/analytics", params={"start": "2020-01-01", "end": "2020-01-02"}).json()
    assert body["summary"]["total"] == 0
    assert body["summary"]["avg_confidence"] is None


@pytest.mark.parametrize(
    "params",
    [{"start": "2026-12-05", "end": "2026-12-01"}, {"model": "bert"}, {"start": "not-a-date"},
     {"source": "x"}],
)
def test_analytics_rejects_bad_filters(client, params):
    assert client.get("/analytics", params=params).status_code == 422


# --- /models ----------------------------------------------------------------

def test_models_endpoint_serves_metrics(client):
    body = client.get("/models").json()
    assert body["metrics_available"] is True
    assert [m["key"] for m in body["models"]] == CLASSICAL_MODELS + ["bilstm", "distilbert"]
    for model in body["models"]:
        assert model["loaded"] is (model["key"] in MODELS)
        metrics = model["metrics"]
        if model["key"] in CLASSICAL_MODELS:
            assert metrics is not None
        if metrics is not None:  # the neural models' appear once they have been trained
            assert 0 < metrics["accuracy"] <= 1
            assert len(metrics["confusion_matrix"]) == 2


def test_models_endpoint_serves_significance(client, monkeypatch, tmp_path):
    from app.services import model_manager

    body = client.get("/models").json()
    significance = model_manager.read_significance()
    assert body["significance"] == significance
    if significance is not None:  # python -m train.significance
        assert set(CLASSICAL_MODELS) <= set(significance["models"])
        saved = {m["key"]: m["metrics"] for m in body["models"]}
        for key in significance["models"]:
            # written from the same test sets as metrics.json: rerun it after retraining
            for name in ("isot", "external", "combined"):
                accuracy = significance["intervals"][key][name]["accuracy"]
                assert accuracy["low"] <= accuracy["estimate"] <= accuracy["high"]
                expected = saved[key] if name == "combined" else saved[key]["by_test_set"][name]
                assert accuracy["estimate"] == pytest.approx(expected["accuracy"], abs=1e-6)

    monkeypatch.setattr(model_manager, "SIGNIFICANCE_FILE", tmp_path / "missing.json")
    assert client.get("/models").json()["significance"] is None


def test_models_endpoint_serves_the_liar_results(client, monkeypatch, tmp_path):
    from app.services import model_manager

    body = client.get("/models").json()
    truth = model_manager.read_truth_eval()
    assert body["truth_eval"] == truth
    if truth is not None:  # python -m train.truth_eval
        # LIAR is for research use only: counts and scores, never statement texts
        keys = set(re.findall(r'"([^"]+)":', json.dumps(truth)))
        assert not keys & {"text", "statement", "statements_text", "examples", "id", "ids"}
        saved = {m["key"]: m["metrics"] for m in body["models"]}
        for key, result in truth["models"].items():
            # scored with the served models: rerun it after retraining
            assert result["trained_at"] == saved[key]["trained_at"], key
            accuracy = result["five_labels"]["intervals"]["accuracy"]
            assert accuracy["low"] <= result["five_labels"]["accuracy"] <= accuracy["high"]

    monkeypatch.setattr(model_manager, "TRUTH_EVAL_FILE", tmp_path / "missing.json")
    assert client.get("/models").json()["truth_eval"] is None


# --- CORS -------------------------------------------------------------------

def test_cors_allows_configured_origin_only(client):
    preflight = {"Access-Control-Request-Method": "POST"}
    ok = client.options("/predict", headers={"Origin": "http://localhost:5173", **preflight})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:5173"
    other = client.options("/predict", headers={"Origin": "http://evil.example", **preflight})
    assert "access-control-allow-origin" not in other.headers
