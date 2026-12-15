"""Record processing time and where each prediction came from.

- processing_ms: model time in ms (NULL for older rows)
- source: 'predict' (single model) or 'compare' (Compare page); existing
  rows were all made by /predict, so the default fills them correctly
- comparison_id: groups the rows saved from one /compare call
- indexes for the history and analytics queries

Revision ID: 0002
Revises: 0001
"""

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade():
    with op.batch_alter_table("predictions") as batch:
        batch.add_column(sa.Column("processing_ms", sa.Float(), nullable=True))
        batch.add_column(
            sa.Column("source", sa.String(16), nullable=False, server_default="predict")
        )
        batch.add_column(sa.Column("comparison_id", sa.String(32), nullable=True))
    op.create_index("ix_predictions_created_at", "predictions", ["created_at"])
    op.create_index("ix_predictions_comparison_id", "predictions", ["comparison_id"])


def downgrade():
    op.drop_index("ix_predictions_comparison_id", table_name="predictions")
    op.drop_index("ix_predictions_created_at", table_name="predictions")
    with op.batch_alter_table("predictions") as batch:
        batch.drop_column("comparison_id")
        batch.drop_column("source")
        batch.drop_column("processing_ms")
