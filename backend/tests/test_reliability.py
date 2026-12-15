"""Error handling, database session handling and logging."""

import logging

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError

from app.database import db as db_module
from app.database.db import get_db
from app.main import app
from app.routes import prediction as prediction_routes
from tests.conftest import REAL_STYLE

SECRET = "postgresql://postgres:hunter2@db:5432"


class _BrokenSession:
    """A session whose every database call fails like a lost connection."""

    def _fail(self, *args, **kwargs):
        raise OperationalError("SELECT 1", {}, Exception(f"could not connect to {SECRET}"))

    query = add = add_all = commit = get = delete = _fail


@pytest.fixture
def broken_db():
    app.dependency_overrides[get_db] = lambda: _BrokenSession()
    yield
    app.dependency_overrides.pop(get_db)


@pytest.mark.parametrize(
    "method, url, body",
    [
        ("get", "/history", None),
        ("get", "/stats", None),
        ("get", "/analytics", None),
        ("delete", "/history", None),
        ("post", "/predict", {"text": REAL_STYLE}),
    ],
)
def test_database_errors_return_503_without_details(client, broken_db, method, url, body):
    response = getattr(client, method)(url, **({"json": body} if body else {}))
    assert response.status_code == 503
    assert response.json() == {"detail": "Database unavailable. Please try again later."}
    assert "hunter2" not in response.text


def test_unexpected_errors_return_a_generic_500(client, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError(f"internal failure near {SECRET}")

    monkeypatch.setattr(prediction_routes, "compare_models", boom)
    with TestClient(app, raise_server_exceptions=False) as raw_client:
        response = raw_client.post("/compare", json={"text": REAL_STYLE})
    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error."}
    assert "hunter2" not in response.text


def test_session_is_rolled_back_and_closed_on_error(monkeypatch):
    events = []

    class FakeSession:
        def rollback(self):
            events.append("rollback")

        def close(self):
            events.append("close")

    monkeypatch.setattr(db_module, "SessionLocal", FakeSession)
    dependency = get_db()
    next(dependency)
    with pytest.raises(ValueError):
        dependency.throw(ValueError("request failed"))
    assert events == ["rollback", "close"]


def test_session_is_closed_after_success(monkeypatch):
    events = []

    class FakeSession:
        def rollback(self):
            events.append("rollback")

        def close(self):
            events.append("close")

    monkeypatch.setattr(db_module, "SessionLocal", FakeSession)
    dependency = get_db()
    next(dependency)
    with pytest.raises(StopIteration):
        next(dependency)
    assert events == ["close"]


def test_requests_are_logged_without_query_strings(client, caplog):
    with caplog.at_level(logging.INFO, logger="app"):
        client.get("/history", params={"q": "private search words"})
    lines = [r.getMessage() for r in caplog.records if r.name == "app"]
    assert any(line.startswith("GET /history -> 200") for line in lines)
    assert all("private search words" not in line for line in lines)


def test_api_documentation_is_served(client):
    schema = client.get("/openapi.json").json()
    assert schema["info"]["title"] == "Fake News Detector API"
    for path in ("/predict", "/compare", "/explain", "/history", "/history/{prediction_id}",
                 "/analytics", "/models/{model_name}/features"):
        assert path in schema["paths"]
    assert client.get("/docs").status_code == 200
