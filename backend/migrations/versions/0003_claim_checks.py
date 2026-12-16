"""Saved claim checks (POST /verify-claims).

A table of its own: the claim check never writes FAKE/REAL into predictions.
- article: the text as checked
- results: the whole response (claims, evidence, summary, versions) as JSON
- the verdict counts, processing time and NLI model, for listing and analysis

Revision ID: 0003
Revises: 0002
"""

import sqlalchemy as sa
from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "claim_checks",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("created_at", sa.DateTime(), nullable=True),
        sa.Column("article", sa.Text(), nullable=False),
        sa.Column("results", sa.JSON(), nullable=False),
        sa.Column("claims_checked", sa.Integer(), nullable=False),
        sa.Column("supported", sa.Integer(), nullable=False),
        sa.Column("contradicted", sa.Integer(), nullable=False),
        sa.Column("not_enough_evidence", sa.Integer(), nullable=False),
        sa.Column("processing_ms", sa.Float(), nullable=False),
        sa.Column("nli_model", sa.String(200), nullable=True),
    )
    op.create_index("ix_claim_checks_id", "claim_checks", ["id"])
    op.create_index("ix_claim_checks_created_at", "claim_checks", ["created_at"])


def downgrade():
    op.drop_index("ix_claim_checks_created_at", table_name="claim_checks")
    op.drop_index("ix_claim_checks_id", table_name="claim_checks")
    op.drop_table("claim_checks")
