"""Migrations: a fresh database and a database created before migrations
existed both end up with the current schema."""

import sqlalchemy as sa
from alembic import command
from alembic.config import Config

from app.database.db import BACKEND_DIR


def _config(connection):
    config = Config(str(BACKEND_DIR / "alembic.ini"))
    config.set_main_option("script_location", str(BACKEND_DIR / "migrations"))
    config.attributes["connection"] = connection
    return config


def _columns(engine):
    return {c["name"] for c in sa.inspect(engine).get_columns("predictions")}


NEW_COLUMNS = {"processing_ms", "source", "comparison_id"}


CLAIM_CHECK_COLUMNS = {
    "id", "created_at", "article", "results", "claims_checked", "supported",
    "contradicted", "not_enough_evidence", "processing_ms", "nli_model",
}


def test_fresh_database_upgrades_and_downgrades(tmp_path):
    engine = sa.create_engine(f"sqlite:///{(tmp_path / 'fresh.db').as_posix()}")
    with engine.begin() as connection:
        command.upgrade(_config(connection), "head")
    assert NEW_COLUMNS <= _columns(engine)
    claim_columns = {c["name"] for c in sa.inspect(engine).get_columns("claim_checks")}
    assert claim_columns == CLAIM_CHECK_COLUMNS

    with engine.begin() as connection:
        command.downgrade(_config(connection), "0002")
    assert not sa.inspect(engine).has_table("claim_checks")
    assert sa.inspect(engine).has_table("predictions")

    with engine.begin() as connection:
        command.downgrade(_config(connection), "base")
    assert not sa.inspect(engine).has_table("predictions")
    engine.dispose()


def test_legacy_database_keeps_rows_and_gets_defaults(tmp_path):
    engine = sa.create_engine(f"sqlite:///{(tmp_path / 'legacy.db').as_posix()}")
    with engine.begin() as connection:
        # The table as Base.metadata.create_all made it before migrations.
        connection.execute(sa.text(
            "CREATE TABLE predictions (id INTEGER PRIMARY KEY, article TEXT, "
            "prediction VARCHAR, confidence FLOAT, model VARCHAR, created_at DATETIME)"
        ))
        connection.execute(sa.text(
            "INSERT INTO predictions (article, prediction, confidence, model, created_at) "
            "VALUES ('old article', 'FAKE', 0.9, 'svm', '2026-01-01 10:00:00')"
        ))

    with engine.begin() as connection:
        command.upgrade(_config(connection), "head")

    assert NEW_COLUMNS <= _columns(engine)
    with engine.connect() as connection:
        row = connection.execute(sa.text(
            "SELECT article, source, processing_ms, comparison_id FROM predictions"
        )).one()
    assert tuple(row) == ("old article", "predict", None, None)
    engine.dispose()
