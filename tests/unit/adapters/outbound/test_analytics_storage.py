"""Unit tests for InMemoryAnalyticsRepository and PostgresAnalyticsRepository (SQLite fixture)."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from nestor.adapters.inbound.web.app import create_app
from nestor.adapters.inbound.web.settings import PipelineMode, WebServerSettings
from nestor.adapters.outbound.storage.analytics import (
    PIPELINE_FAILURE_CATEGORY,
    UNASSIGNED_COURSE_NAME,
    AnalyticsRepository,
    InMemoryAnalyticsRepository,
    PostgresAnalyticsRepository,
)
from nestor.adapters.outbound.storage.course_repository import (
    CourseRecord,
    InMemoryCourseRepository,
)
from nestor.adapters.outbound.storage.models import Base, CourseModel, SessionModel
from nestor.domain.contracts.dtc import CourseMetadata
from nestor.pipeline.conspect.state import ConspectStatus
from nestor.pipeline.preprocessing import PreprocessingTelemetry
from nestor.pipeline.session import (
    SessionManager,
    SessionStateEvent,
    SessionStatus,
    TaskSession,
)
from nestor.ports.compiler import LatexError, LatexErrorKind


class _AsyncSessionAdapter:
    """Minimal async wrapper around a sync SQLAlchemy Session for SQLite unit tests."""

    def __init__(self, sync_session: Session) -> None:
        self._sync = sync_session

    async def execute(self, stmt: Any) -> Any:
        return self._sync.execute(stmt)


def _make_sqlite_session_factory() -> tuple[Any, sessionmaker[Session]]:
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    sync_factory = sessionmaker(bind=engine, expire_on_commit=False)

    @asynccontextmanager
    async def _factory() -> AsyncIterator[_AsyncSessionAdapter]:
        with sync_factory() as sync_db:
            yield _AsyncSessionAdapter(sync_db)

    return _factory, sync_factory


def _build_sample_sessions() -> list[TaskSession]:
    t0 = datetime(2026, 1, 10, 10, 0, 0, tzinfo=UTC)

    math_meta = CourseMetadata(
        course_id="math-analysis",
        course_title="Mathematical Analysis",
        lecture_title="Compactness",
        language="en",
    )
    linalg_meta = CourseMetadata(
        course_id="linear-algebra",
        course_title="Linear Algebra",
        lecture_title="Eigenvalues",
        language="en",
    )

    # 1. Completed session with preprocessing telemetry, conspect loop, and compile interval
    s1 = TaskSession(
        session_id="sess-1",
        thread_id="thread-1",
        status=SessionStatus.COMPLETED,
        course_metadata=math_meta,
        created_at=t0,
        updated_at=t0 + timedelta(seconds=55),
        started_at=t0 + timedelta(seconds=5),
        completed_at=t0 + timedelta(seconds=55),
        conspect_status=ConspectStatus.COMPLETED,
        preprocessing_telemetry=PreprocessingTelemetry(
            total_duration_seconds=12.0,
            audio_stage_duration_seconds=3.0,
            video_stage_duration_seconds=4.0,
            extraction_stage_duration_seconds=5.0,
            processed_frame_count=10,
            audio_segment_count=1,
            batch_count=1,
            extracted_block_count=2,
        ),
        state_history=[
            SessionStateEvent(
                from_status=None,
                to_status=SessionStatus.PENDING,
                timestamp=t0,
                reason="Session created",
            ),
            SessionStateEvent(
                from_status=SessionStatus.PENDING,
                to_status=SessionStatus.PREPROCESSING,
                timestamp=t0 + timedelta(seconds=5),
                reason="Starting lecture preprocessing",
            ),
            SessionStateEvent(
                from_status=SessionStatus.PREPROCESSING,
                to_status=SessionStatus.AGENT_LOOP,
                timestamp=t0 + timedelta(seconds=17),
                reason="Preprocessing complete; starting conspect agent loop",
            ),
            SessionStateEvent(
                from_status=SessionStatus.AGENT_LOOP,
                to_status=SessionStatus.HITL_PAUSE,
                timestamp=t0 + timedelta(seconds=47),
                reason="Human review before compile",
            ),
            SessionStateEvent(
                from_status=SessionStatus.HITL_PAUSE,
                to_status=SessionStatus.AGENT_LOOP,
                timestamp=t0 + timedelta(seconds=50),
                reason="Recompiling LaTeX after Human-in-the-Loop review",
            ),
            SessionStateEvent(
                from_status=SessionStatus.AGENT_LOOP,
                to_status=SessionStatus.COMPLETED,
                timestamp=t0 + timedelta(seconds=55),
                reason="Human-edited LaTeX compiled successfully",
            ),
        ],
    )

    # 2. Failed session with compiler errors (math-analysis)
    s2 = TaskSession(
        session_id="sess-2",
        thread_id="thread-2",
        status=SessionStatus.FAILED,
        course_metadata=math_meta,
        created_at=t0,
        updated_at=t0 + timedelta(seconds=30),
        started_at=t0 + timedelta(seconds=2),
        completed_at=t0 + timedelta(seconds=30),
        conspect_status=ConspectStatus.FAILED,
        preprocessing_telemetry=PreprocessingTelemetry(
            total_duration_seconds=8.0,
            audio_stage_duration_seconds=2.0,
            video_stage_duration_seconds=2.0,
            extraction_stage_duration_seconds=4.0,
            processed_frame_count=8,
            audio_segment_count=1,
            batch_count=1,
            extracted_block_count=1,
        ),
        compiler_errors=[
            LatexError(
                message="Undefined control sequence",
                line=10,
                kind=LatexErrorKind.UNDEFINED_CONTROL_SEQUENCE,
            ),
            LatexError(
                message="Missing $ inserted",
                line=12,
                kind=LatexErrorKind.SYNTAX,
            ),
        ],
        error_message="Compilation failed",
        state_history=[
            SessionStateEvent(
                from_status=None,
                to_status=SessionStatus.PENDING,
                timestamp=t0,
                reason="Session created",
            ),
            SessionStateEvent(
                from_status=SessionStatus.PENDING,
                to_status=SessionStatus.PREPROCESSING,
                timestamp=t0 + timedelta(seconds=2),
                reason="Starting lecture preprocessing",
            ),
            SessionStateEvent(
                from_status=SessionStatus.PREPROCESSING,
                to_status=SessionStatus.AGENT_LOOP,
                timestamp=t0 + timedelta(seconds=10),
                reason="Starting conspect agent loop",
            ),
            SessionStateEvent(
                from_status=SessionStatus.AGENT_LOOP,
                to_status=SessionStatus.FAILED,
                timestamp=t0 + timedelta(seconds=30),
                reason="Conspect execution failed",
            ),
        ],
    )

    # 3. Failed session without compiler_errors -> pipeline_failure (linear-algebra)
    s3 = TaskSession(
        session_id="sess-3",
        thread_id="thread-3",
        status=SessionStatus.FAILED,
        course_metadata=linalg_meta,
        created_at=t0,
        updated_at=t0 + timedelta(seconds=10),
        started_at=t0,
        completed_at=t0 + timedelta(seconds=10),
        error_message="ffmpeg exited with non-zero code",
        state_history=[
            SessionStateEvent(
                from_status=None,
                to_status=SessionStatus.PENDING,
                timestamp=t0,
                reason="Session created",
            ),
            SessionStateEvent(
                from_status=SessionStatus.PENDING,
                to_status=SessionStatus.PREPROCESSING,
                timestamp=t0,
                reason="Starting lecture preprocessing",
            ),
            SessionStateEvent(
                from_status=SessionStatus.PREPROCESSING,
                to_status=SessionStatus.FAILED,
                timestamp=t0 + timedelta(seconds=10),
                reason="Pipeline execution failed",
            ),
        ],
    )

    # 4. Paused session (linear-algebra)
    s4 = TaskSession(
        session_id="sess-4",
        thread_id="thread-4",
        status=SessionStatus.HITL_PAUSE,
        course_metadata=linalg_meta,
        created_at=t0,
        updated_at=t0 + timedelta(seconds=5),
        started_at=t0,
        compiler_errors=[
            LatexError(
                message="Undefined control sequence",
                line=4,
                kind=LatexErrorKind.UNDEFINED_CONTROL_SEQUENCE,
            ),
        ],
        state_history=[],
    )

    # 5. Pending session without course metadata -> Unassigned
    s5 = TaskSession(
        session_id="sess-5",
        thread_id="thread-5",
        status=SessionStatus.PENDING,
        course_metadata=None,
        created_at=t0,
        updated_at=t0,
        state_history=[],
    )

    # 6. Active session in AGENT_LOOP (math-analysis)
    s6 = TaskSession(
        session_id="sess-6",
        thread_id="thread-6",
        status=SessionStatus.AGENT_LOOP,
        course_metadata=math_meta,
        created_at=t0,
        updated_at=t0,
        started_at=t0,
        state_history=[],
    )

    return [s1, s2, s3, s4, s5, s6]


def _assert_expected_metrics(stats: Any) -> None:
    assert stats.total_sessions == 6
    assert stats.completed_sessions == 1
    assert stats.failed_sessions == 2
    assert stats.paused_sessions == 1
    assert stats.pending_sessions == 1
    assert stats.active_sessions == 1
    # 1 completed / (1 completed + 2 failed) = 0.3333
    assert stats.success_rate == pytest.approx(0.3333, rel=1e-4)

    # Preprocessing: s1=12.0, s2=8.0, s3=10.0 (from history) -> avg 10.0
    assert stats.stage_durations.preprocessing_seconds == pytest.approx(10.0, rel=1e-4)
    # Conspect: s1=30.0 (17->47), s2=20.0 (10->30) -> avg 25.0
    assert stats.stage_durations.conspect_seconds == pytest.approx(25.0, rel=1e-4)
    # Compile: s1=5.0 (50->55) -> avg 5.0
    assert stats.stage_durations.compile_seconds == pytest.approx(5.0, rel=1e-4)

    error_map = {item.category: item.count for item in stats.error_breakdown}
    assert error_map == {
        LatexErrorKind.UNDEFINED_CONTROL_SEQUENCE.value: 2,
        LatexErrorKind.SYNTAX.value: 1,
        PIPELINE_FAILURE_CATEGORY: 1,
    }

    course_map = {item.course_id: item for item in stats.course_distribution}
    assert set(course_map.keys()) == {"math-analysis", "linear-algebra", None}

    math_course = course_map["math-analysis"]
    assert math_course.course_name == "Mathematical Analysis"
    assert math_course.total_sessions == 3
    assert math_course.completed_sessions == 1
    assert math_course.failed_sessions == 1
    assert math_course.paused_sessions == 0

    linalg_course = course_map["linear-algebra"]
    assert linalg_course.course_name == "Linear Algebra"
    assert linalg_course.total_sessions == 2
    assert linalg_course.completed_sessions == 0
    assert linalg_course.failed_sessions == 1
    assert linalg_course.paused_sessions == 1

    unassigned = course_map[None]
    assert unassigned.course_name == UNASSIGNED_COURSE_NAME
    assert unassigned.total_sessions == 1
    assert unassigned.completed_sessions == 0
    assert unassigned.failed_sessions == 0
    assert unassigned.paused_sessions == 0


@pytest.mark.asyncio
async def test_in_memory_analytics_repository_empty_and_populated() -> None:
    """InMemoryAnalyticsRepository computes accurate metrics on empty and populated stores."""
    session_store = SessionManager()
    course_repo = InMemoryCourseRepository(
        initial_courses=[
            CourseRecord(id="math-analysis", name="Mathematical Analysis"),
            CourseRecord(id="linear-algebra", name="Linear Algebra"),
        ]
    )
    repo = InMemoryAnalyticsRepository(session_store, course_repo)
    assert isinstance(repo, AnalyticsRepository)

    empty_stats = await repo.get_admin_stats()
    assert empty_stats.total_sessions == 0
    assert empty_stats.success_rate == 0.0
    assert empty_stats.stage_durations.preprocessing_seconds is None
    assert empty_stats.stage_durations.conspect_seconds is None
    assert empty_stats.stage_durations.compile_seconds is None
    assert empty_stats.error_breakdown == []
    assert empty_stats.course_distribution == []

    for sample in _build_sample_sessions():
        session_store._sessions[sample.session_id] = sample

    stats = await repo.get_admin_stats()
    _assert_expected_metrics(stats)

    # Verify individual query methods match the combined snapshot
    assert (await repo.get_status_counts()).model_dump() == pytest.approx(
        stats.model_dump(
            include={
                "total_sessions",
                "completed_sessions",
                "failed_sessions",
                "paused_sessions",
                "pending_sessions",
                "active_sessions",
                "success_rate",
            }
        )
    )
    assert await repo.get_stage_duration_averages() == stats.stage_durations
    assert await repo.get_error_breakdown() == stats.error_breakdown
    assert await repo.get_course_distribution() == stats.course_distribution


@pytest.mark.asyncio
async def test_postgres_analytics_repository_sqlite_fixture() -> None:
    """PostgresAnalyticsRepository produces identical aggregations against a SQLite ORM database."""
    async_factory, sync_factory = _make_sqlite_session_factory()
    repo = PostgresAnalyticsRepository(async_factory)
    assert isinstance(repo, AnalyticsRepository)

    empty_stats = await repo.get_admin_stats()
    assert empty_stats.total_sessions == 0
    assert empty_stats.success_rate == 0.0
    assert empty_stats.error_breakdown == []
    assert empty_stats.course_distribution == []

    with sync_factory() as db:
        db.add_all(
            [
                CourseModel(id="math-analysis", name="Mathematical Analysis", language="en"),
                CourseModel(id="linear-algebra", name="Linear Algebra", language="en"),
            ]
        )
        for sample in _build_sample_sessions():
            db.add(SessionModel.from_task_session(sample))
        db.commit()

    stats = await repo.get_admin_stats()
    _assert_expected_metrics(stats)

    status_counts = await repo.get_status_counts()
    assert status_counts.total_sessions == stats.total_sessions
    assert status_counts.completed_sessions == stats.completed_sessions
    assert status_counts.failed_sessions == stats.failed_sessions
    assert status_counts.paused_sessions == stats.paused_sessions
    assert status_counts.success_rate == stats.success_rate
    assert await repo.get_stage_duration_averages() == stats.stage_durations
    assert await repo.get_error_breakdown() == stats.error_breakdown
    assert await repo.get_course_distribution() == stats.course_distribution


def test_create_app_wires_postgres_analytics_repository_when_database_url_is_set() -> None:
    """create_app initializes PostgresAnalyticsRepository when database_url is configured."""
    settings = WebServerSettings(
        _env_file=None,  # type: ignore[call-arg]
        pipeline_mode=PipelineMode.DEMO,
        database_url="postgresql+asyncpg://nestor:nestor@localhost:5432/nestor",
    )
    app = create_app(settings=settings)
    assert isinstance(app.state.analytics_repository, PostgresAnalyticsRepository)
