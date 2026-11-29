"""Create runtime_configs table for mutable runtime configuration overrides.

Revision ID: 0002_runtime_configs
Revises: 0001_initial_schema
Create Date: 2026-11-29 19:05:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "0002_runtime_configs"
down_revision: str | Sequence[str] | None = "0001_initial_schema"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_JSON_TYPE = sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql")


def upgrade() -> None:
    """Create the runtime_configs key-value override table."""
    op.create_table(
        "runtime_configs",
        sa.Column("key", sa.String(length=128), nullable=False),
        sa.Column("value", _JSON_TYPE, nullable=True),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("CURRENT_TIMESTAMP"),
        ),
        sa.Column("updated_by", sa.String(length=128), nullable=True),
        sa.PrimaryKeyConstraint("key"),
    )


def downgrade() -> None:
    """Drop the runtime_configs table."""
    op.drop_table("runtime_configs")
