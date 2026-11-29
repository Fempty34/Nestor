"""Unit tests for PostgreSQL configuration, ORM round-trips, PostgresSaver, and migrations."""

from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from nestor.adapters.inbound.web.app import create_app
from nestor.adapters.inbound.web.settings import PipelineMode, WebServerSettings
from nestor.adapters.outbound.storage.course_repository import (
    DEFAULT_COURSE_RECORDS,
    InMemoryCourseRepository,
    PostgresCourseRepository,
)
from nestor.adapters.outbound.storage.database import (
    create_async_db_engine,
    create_session_factory,
)
from nestor.adapters.outbound.storage.migrations import resolve_alembic_ini_path
from nestor.adapters.outbound.storage.models import SessionModel
from nestor.adapters.outbound.storage.session_store import PostgresSessionManager
from nestor.core.config.database import DatabaseConfig, to_asyncpg_url, to_psycopg_url
from nestor.domain.contracts.dtc import (
    CourseMetadata,
    DTCBlock,
    DTCBlockMetadata,
    LectureDTC,
    TimeRange,
)
from nestor.pipeline.conspect.graph import create_postgres_checkpointer, create_psycopg_pool
from nestor.pipeline.conspect.state import (
    ConspectStatus,
    CritiqueIssue,
    CritiqueReport,
    CritiqueSeverity,
)
from nestor.pipeline.session import (
    SessionAlreadyExistsError,
    SessionNotFoundError,
    SessionStatus,
    SessionStore,
    build_initial_session,
)
from nestor.ports.compiler import LatexError, LatexErrorKind


def test_dsn_normalization_helpers() -> None:
    """Both SQLAlchemy asyncpg and psycopg DSN helpers normalize all Postgres schemes."""
    raw = "postgres://nestor:secret@db:5432/nestor"
    assert to_asyncpg_url(raw) == "postgresql+asyncpg://nestor:secret@db:5432/nestor"
    assert to_psycopg_url(raw) == "postgresql://nestor:secret@db:5432/nestor"

    asyncpg_dsn = "postgresql+asyncpg://nestor:secret@db:5432/nestor"
    assert to_asyncpg_url(asyncpg_dsn) == asyncpg_dsn
    assert to_psycopg_url(asyncpg_dsn) == "postgresql://nestor:secret@db:5432/nestor"


def test_database_config_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """DatabaseConfig.from_env loads DSN and pool settings from environment variables."""
    monkeypatch.delenv("NESTOR_DATABASE_URL", raising=False)
    monkeypatch.delenv("NESTOR_WEB_DATABASE_URL", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    assert DatabaseConfig.from_env() is None

    monkeypatch.setenv("NESTOR_WEB_DATABASE_URL", "postgresql://user:pass@localhost:5432/nestor")
    monkeypatch.setenv("NESTOR_DB_POOL_SIZE", "8")
    monkeypatch.setenv("NESTOR_DB_MAX_OVERFLOW", "4")
    cfg = DatabaseConfig.from_env()
    assert cfg is not None
    assert cfg.asyncpg_url == "postgresql+asyncpg://user:pass@localhost:5432/nestor"
    assert cfg.psycopg_url == "postgresql://user:pass@localhost:5432/nestor"
    assert cfg.pool_size == 8
    assert cfg.max_overflow == 4


def test_async_engine_and_session_factory_creation() -> None:
    """create_async_db_engine and create_session_factory configure asyncpg cleanly."""
    cfg = DatabaseConfig(url="postgresql://nestor:nestor@localhost:5432/nestor")
    engine = create_async_db_engine(cfg)
    factory = create_session_factory(engine)
    assert engine.url.drivername == "postgresql+asyncpg"
    assert factory.kw["expire_on_commit"] is False


def test_session_model_round_trip_preserves_all_artifacts() -> None:
    """SessionModel.from_task_session and to_task_session preserve domain artifacts losslessly."""
    metadata = CourseMetadata(
        course_id="math-analysis",
        course_title="Mathematical Analysis",
        lecture_title="Compactness",
        language="en",
    )
    lecture = LectureDTC(
        course_metadata=metadata,
        blocks=[
            DTCBlock(
                index=0,
                time_range=TimeRange(start=0.0, end=30.0),
                board_content=r"\int_0^\infty e^{-x^2}\,dx",
                lector_speech="Gaussian integral.",
                metadata=DTCBlockMetadata(confidence=0.95, has_formula=True),
            )
        ],
    )
    initial = build_initial_session(
        session_id="sess-rt-1",
        thread_id="thread-rt-1",
        video_path=Path("/data/uploads/lecture.mp4"),
        course_metadata=metadata,
        lecture=lecture,
    ).model_copy(
        update={
            "status": SessionStatus.HITL_PAUSE,
            "started_at": datetime.now(UTC),
            "conspect_status": ConspectStatus.COMPILING,
            "draft_tex": r"\documentclass{article}\begin{document}Hi\end{document}",
            "pdf_bytes": b"%PDF-1.4\n",
            "critique": CritiqueReport(
                accepted=False,
                summary="Check index.",
                issues=[
                    CritiqueIssue(
                        block_index=0,
                        line=1,
                        end_line=1,
                        excerpt="Hi",
                        severity=CritiqueSeverity.WARNING,
                        category="notation",
                        description="Minor notation issue.",
                    )
                ],
            ),
            "compiler_errors": [
                LatexError(
                    message="Undefined control sequence.",
                    line=10,
                    kind=LatexErrorKind.UNDEFINED_CONTROL_SEQUENCE,
                    context=r"\foo",
                )
            ],
            "execution_trace": ["drafting", "critic"],
            "pending_nodes": ["compiler"],
            "human_notes": "Verify upper bound",
            "hitl_reason": "Ambiguous math",
        }
    )

    orm_row = SessionModel.from_task_session(initial)
    restored = orm_row.to_task_session()
    assert restored == initial


@pytest.mark.asyncio
async def test_create_postgres_checkpointer_pool_configures_serde_and_pool() -> None:
    """create_psycopg_pool and create_postgres_checkpointer wire AsyncPostgresSaver with Nestor serde."""
    pool = create_psycopg_pool(
        "postgresql+asyncpg://nestor:nestor@localhost:5432/nestor",
        min_size=1,
        max_size=4,
    )
    saver = create_postgres_checkpointer(pool)
    assert isinstance(saver, AsyncPostgresSaver)
    assert saver.conn is pool
    assert pool.min_size == 1
    assert pool.max_size == 4


def test_alembic_ini_and_migration_script_exist() -> None:
    """Alembic configuration and initial schema migration script are present."""
    ini_path = resolve_alembic_ini_path()
    assert ini_path.is_file()
    migration_file = (
        ini_path.parent / "migrations" / "versions" / "0001_initial_courses_and_sessions.py"
    )
    assert migration_file.is_file()


@pytest.mark.asyncio
async def test_in_memory_course_repository_and_postgres_session_manager_contract() -> None:
    """InMemoryCourseRepository and PostgresSessionManager satisfy their protocols."""
    repo = InMemoryCourseRepository()
    courses = await repo.list_courses()
    assert len(courses) == len(DEFAULT_COURSE_RECORDS)
    await repo.upsert_course("topology", name="General Topology")
    fetched = await repo.get_course("topology")
    assert fetched is not None
    assert fetched.name == "General Topology"

    # Verify PostgresSessionManager handles NotFound / AlreadyExists with mocked AsyncSession.
    mock_db = AsyncMock()
    mock_db.add = MagicMock()
    mock_db.get.return_value = None
    mock_factory = MagicMock()
    mock_factory.return_value.__aenter__ = AsyncMock(return_value=mock_db)
    mock_factory.return_value.__aexit__ = AsyncMock(return_value=False)

    manager = PostgresSessionManager(mock_factory)
    assert isinstance(manager, SessionStore)

    with pytest.raises(SessionNotFoundError):
        await manager.get_session("missing-id")

    from sqlalchemy.exc import IntegrityError

    mock_db.commit.side_effect = IntegrityError("dup", {}, Exception("duplicate key"))
    with pytest.raises(SessionAlreadyExistsError):
        await manager.create_session(session_id="dup-id")

    course_repo = PostgresCourseRepository(mock_factory)
    mock_db.get.return_value = None
    assert await course_repo.get_course("missing") is None


def test_create_app_wires_postgres_components_when_database_url_is_set() -> None:
    """create_app initializes PostgresSessionManager, PostgresCourseRepository, and psycopg pool."""
    settings = WebServerSettings(
        pipeline_mode=PipelineMode.DEMO,
        database_url="postgresql+asyncpg://nestor:nestor@localhost:5432/nestor",
    )
    app = create_app(settings=settings)
    assert isinstance(app.state.orchestrator.session_manager, PostgresSessionManager)
    assert isinstance(app.state.course_repository, PostgresCourseRepository)
    assert app.state.pg_checkpointer_pool is not None
    assert app.state.db_engine is not None
