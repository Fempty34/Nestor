"""Create initial courses and sessions tables for PostgreSQL persistence.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-11-29 13:45:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "0001_initial_schema"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_JSON_TYPE = sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql")


def upgrade() -> None:
    """Create courses and sessions tables and seed default courses."""
    op.create_table(
        "courses",
        sa.Column("id", sa.String(length=128), nullable=False),
        sa.Column("name", sa.String(length=255), nullable=False),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column("language", sa.String(length=16), nullable=False, server_default="en"),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("CURRENT_TIMESTAMP"),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("CURRENT_TIMESTAMP"),
        ),
        sa.PrimaryKeyConstraint("id"),
    )

    op.create_table(
        "sessions",
        sa.Column("session_id", sa.String(length=128), nullable=False),
        sa.Column("thread_id", sa.String(length=255), nullable=False),
        sa.Column("course_id", sa.String(length=128), nullable=True),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("video_path", sa.Text(), nullable=True),
        sa.Column("course_metadata", _JSON_TYPE, nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("lecture", _JSON_TYPE, nullable=True),
        sa.Column("preprocessing_telemetry", _JSON_TYPE, nullable=True),
        sa.Column("conspect_status", sa.String(length=32), nullable=True),
        sa.Column("draft_tex", sa.Text(), nullable=True),
        sa.Column("pdf_bytes", sa.LargeBinary(), nullable=True),
        sa.Column("critique", _JSON_TYPE, nullable=True),
        sa.Column("compiler_errors", _JSON_TYPE, nullable=False),
        sa.Column("execution_trace", _JSON_TYPE, nullable=False),
        sa.Column("pending_nodes", _JSON_TYPE, nullable=False),
        sa.Column("human_notes", sa.Text(), nullable=True),
        sa.Column("hitl_reason", sa.Text(), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("state_history", _JSON_TYPE, nullable=False),
        sa.ForeignKeyConstraint(["course_id"], ["courses.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("session_id"),
    )
    op.create_index("ix_sessions_thread_id", "sessions", ["thread_id"], unique=False)
    op.create_index("ix_sessions_status", "sessions", ["status"], unique=False)
    op.create_index("ix_sessions_course_id", "sessions", ["course_id"], unique=False)
    op.create_index("ix_sessions_created_at", "sessions", ["created_at"], unique=False)

    op.execute(
        sa.text(
            """
            INSERT INTO courses (id, name, language)
            VALUES
                ('math-analysis', 'Mathematical Analysis', 'en'),
                ('linear-algebra', 'Linear Algebra', 'en'),
                ('discrete-math', 'Discrete Math', 'en')
            ON CONFLICT (id) DO NOTHING
            """
        )
    )


def downgrade() -> None:
    """Drop sessions and courses tables."""
    op.drop_index("ix_sessions_created_at", table_name="sessions")
    op.drop_index("ix_sessions_course_id", table_name="sessions")
    op.drop_index("ix_sessions_status", table_name="sessions")
    op.drop_index("ix_sessions_thread_id", table_name="sessions")
    op.drop_table("sessions")
    op.drop_table("courses")
