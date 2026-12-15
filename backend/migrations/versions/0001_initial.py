"""Baseline: the predictions table as created before migrations existed.

Databases created earlier by Base.metadata.create_all already have this
table, so it is only created when missing.

Revision ID: 0001
Revises:
"""

import sqlalchemy as sa
from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade():
    if sa.inspect(op.get_bind()).has_table("predictions"):
        return
    op.create_table(
        "predictions",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("article", sa.Text()),
        sa.Column("prediction", sa.String()),
        sa.Column("confidence", sa.Float()),
        sa.Column("model", sa.String()),
        sa.Column("created_at", sa.DateTime()),
    )
    op.create_index("ix_predictions_id", "predictions", ["id"])


def downgrade():
    op.drop_index("ix_predictions_id", table_name="predictions")
    op.drop_table("predictions")
