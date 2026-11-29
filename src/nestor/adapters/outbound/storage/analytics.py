"""Analytics aggregation queries for lecture processing sessions and courses."""

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from nestor.adapters.outbound.storage.course_repository import CourseRepository
from nestor.adapters.outbound.storage.models import CourseModel, SessionModel
from nestor.pipeline.preprocessing import PreprocessingTelemetry
from nestor.pipeline.session import SessionStateEvent, SessionStatus, SessionStore, TaskSession
from nestor.ports.compiler import LatexError

UNASSIGNED_COURSE_NAME = "Unassigned"
PIPELINE_FAILURE_CATEGORY = "pipeline_failure"


class StatusCounts(BaseModel):
    """Aggregated session counts by lifecycle status and completion success rate."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    total_sessions: int = Field(ge=0)
    completed_sessions: int = Field(ge=0)
    failed_sessions: int = Field(ge=0)
    paused_sessions: int = Field(ge=0)
    pending_sessions: int = Field(ge=0)
    active_sessions: int = Field(ge=0)
    success_rate: float = Field(ge=0.0, le=1.0)


class StageDurationAverages(BaseModel):
    """Mean execution duration in seconds across pipeline stages."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    preprocessing_seconds: float | None = Field(default=None, ge=0.0)
    conspect_seconds: float | None = Field(default=None, ge=0.0)
    compile_seconds: float | None = Field(default=None, ge=0.0)


class ErrorBreakdownItem(BaseModel):
    """Count of recorded errors grouped by diagnostic category."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    category: str = Field(min_length=1)
    count: int = Field(ge=0)


class CourseDistributionItem(BaseModel):
    """Per-course session counts broken down by outcome."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    course_id: str | None = None
    course_name: str = Field(min_length=1)
    total_sessions: int = Field(ge=0)
    completed_sessions: int = Field(ge=0)
    failed_sessions: int = Field(ge=0)
    paused_sessions: int = Field(ge=0)


class AdminStatsSnapshot(BaseModel):
    """Complete aggregated analytics payload for the admin dashboard."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    total_sessions: int = Field(ge=0)
    completed_sessions: int = Field(ge=0)
    failed_sessions: int = Field(ge=0)
    paused_sessions: int = Field(ge=0)
    pending_sessions: int = Field(ge=0)
    active_sessions: int = Field(ge=0)
    success_rate: float = Field(ge=0.0, le=1.0)
    stage_durations: StageDurationAverages
    error_breakdown: list[ErrorBreakdownItem] = Field(default_factory=list)
    course_distribution: list[CourseDistributionItem] = Field(default_factory=list)


@runtime_checkable
class AnalyticsRepository(Protocol):
    """Structural contract for querying aggregated session and course analytics."""

    async def get_status_counts(self) -> StatusCounts: ...

    async def get_stage_duration_averages(self) -> StageDurationAverages: ...

    async def get_error_breakdown(self) -> list[ErrorBreakdownItem]: ...

    async def get_course_distribution(self) -> list[CourseDistributionItem]: ...

    async def get_admin_stats(self) -> AdminStatsSnapshot: ...


def _ensure_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _compute_status_counts(counts_by_status: Mapping[str, int]) -> StatusCounts:
    completed = counts_by_status.get(SessionStatus.COMPLETED.value, 0)
    failed = counts_by_status.get(SessionStatus.FAILED.value, 0)
    paused = counts_by_status.get(SessionStatus.HITL_PAUSE.value, 0)
    pending = counts_by_status.get(SessionStatus.PENDING.value, 0)
    active = counts_by_status.get(SessionStatus.PREPROCESSING.value, 0) + counts_by_status.get(
        SessionStatus.AGENT_LOOP.value, 0
    )
    total = sum(counts_by_status.values())
    terminal = completed + failed
    success_rate = round(completed / terminal, 4) if terminal > 0 else 0.0
    return StatusCounts(
        total_sessions=total,
        completed_sessions=completed,
        failed_sessions=failed,
        paused_sessions=paused,
        pending_sessions=pending,
        active_sessions=active,
        success_rate=success_rate,
    )


def _normalize_state_history(
    raw_history: Sequence[SessionStateEvent | Mapping[str, Any]],
) -> list[SessionStateEvent]:
    events: list[SessionStateEvent] = []
    for item in raw_history:
        if isinstance(item, SessionStateEvent):
            events.append(item)
        else:
            events.append(SessionStateEvent.model_validate(item))
    return events


def _is_compile_transition(reason: str | None) -> bool:
    if not reason:
        return False
    lowered = reason.lower()
    return "compil" in lowered


def _extract_session_stage_durations(
    *,
    status: str,
    started_at: datetime | None,
    completed_at: datetime | None,
    preprocessing_telemetry: PreprocessingTelemetry | Mapping[str, Any] | None,
    state_history: Sequence[SessionStateEvent | Mapping[str, Any]],
    has_conspect_activity: bool,
) -> tuple[float | None, float | None, float | None]:
    events = _normalize_state_history(state_history)

    prep_duration: float | None = None
    if preprocessing_telemetry is not None:
        if isinstance(preprocessing_telemetry, PreprocessingTelemetry):
            prep_duration = preprocessing_telemetry.total_duration_seconds
        else:
            raw_total = preprocessing_telemetry.get("total_duration_seconds")
            if raw_total is not None:
                prep_duration = float(raw_total)

    prep_from_history = 0.0
    has_prep_interval = False
    conspect_duration = 0.0
    has_conspect_interval = False
    compile_duration = 0.0
    has_compile_interval = False

    for idx, event in enumerate(events[:-1]):
        next_event = events[idx + 1]
        delta = max(
            0.0,
            (_ensure_utc(next_event.timestamp) - _ensure_utc(event.timestamp)).total_seconds(),
        )
        if event.to_status == SessionStatus.PREPROCESSING:
            prep_from_history += delta
            has_prep_interval = True
        elif event.to_status == SessionStatus.AGENT_LOOP:
            if _is_compile_transition(event.reason):
                compile_duration += delta
                has_compile_interval = True
            else:
                conspect_duration += delta
                has_conspect_interval = True

    if prep_duration is None and has_prep_interval:
        prep_duration = prep_from_history

    resolved_conspect: float | None = conspect_duration if has_conspect_interval else None
    if (
        resolved_conspect is None
        and has_conspect_activity
        and started_at is not None
        and completed_at is not None
        and status in (SessionStatus.COMPLETED.value, SessionStatus.FAILED.value)
    ):
        total_elapsed = max(
            0.0, (_ensure_utc(completed_at) - _ensure_utc(started_at)).total_seconds()
        )
        resolved_conspect = max(0.0, total_elapsed - (prep_duration or 0.0))

    resolved_compile: float | None = compile_duration if has_compile_interval else None
    return prep_duration, resolved_conspect, resolved_compile


def _average_or_none(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return round(sum(values) / len(values), 4)


def _compute_stage_duration_averages(
    samples: Sequence[tuple[float | None, float | None, float | None]],
) -> StageDurationAverages:
    prep_values = [prep for prep, _, _ in samples if prep is not None]
    conspect_values = [conspect for _, conspect, _ in samples if conspect is not None]
    compile_values = [comp for _, _, comp in samples if comp is not None]
    return StageDurationAverages(
        preprocessing_seconds=_average_or_none(prep_values),
        conspect_seconds=_average_or_none(conspect_values),
        compile_seconds=_average_or_none(compile_values),
    )


def _accumulate_error_counts(
    counter: Counter[str],
    *,
    status: str,
    compiler_errors: Sequence[LatexError | Mapping[str, Any]],
    error_message: str | None,
) -> None:
    if compiler_errors:
        for err in compiler_errors:
            if isinstance(err, LatexError):
                counter[err.kind.value] += 1
            else:
                validated = LatexError.model_validate(err)
                counter[validated.kind.value] += 1
        return

    if status == SessionStatus.FAILED.value or (
        error_message is not None and error_message.strip()
    ):
        counter[PIPELINE_FAILURE_CATEGORY] += 1


def _format_error_breakdown(counter: Counter[str]) -> list[ErrorBreakdownItem]:
    items = [ErrorBreakdownItem(category=cat, count=cnt) for cat, cnt in counter.items() if cnt > 0]
    items.sort(key=lambda item: (-item.count, item.category))
    return items


def _sort_course_distribution(
    items: Sequence[CourseDistributionItem],
) -> list[CourseDistributionItem]:
    return sorted(
        items,
        key=lambda item: (-item.total_sessions, item.course_name, item.course_id or ""),
    )


class InMemoryAnalyticsRepository:
    """In-memory analytics aggregator backed by ``SessionStore`` and ``CourseRepository``."""

    def __init__(
        self,
        session_store: SessionStore,
        course_repository: CourseRepository,
    ) -> None:
        self._session_store = session_store
        self._course_repository = course_repository

    async def get_status_counts(self) -> StatusCounts:
        sessions = await self._session_store.list_sessions()
        counts = Counter(session.status.value for session in sessions)
        return _compute_status_counts(counts)

    async def get_stage_duration_averages(self) -> StageDurationAverages:
        sessions = await self._session_store.list_sessions()
        samples = [
            _extract_session_stage_durations(
                status=session.status.value,
                started_at=session.started_at,
                completed_at=session.completed_at,
                preprocessing_telemetry=session.preprocessing_telemetry,
                state_history=session.state_history,
                has_conspect_activity=(
                    session.conspect_status is not None or bool(session.execution_trace)
                ),
            )
            for session in sessions
        ]
        return _compute_stage_duration_averages(samples)

    async def get_error_breakdown(self) -> list[ErrorBreakdownItem]:
        sessions = await self._session_store.list_sessions()
        counter: Counter[str] = Counter()
        for session in sessions:
            _accumulate_error_counts(
                counter,
                status=session.status.value,
                compiler_errors=session.compiler_errors,
                error_message=session.error_message,
            )
        return _format_error_breakdown(counter)

    async def get_course_distribution(self) -> list[CourseDistributionItem]:
        sessions = await self._session_store.list_sessions()
        courses = await self._course_repository.list_courses()
        course_names = {course.id: course.name for course in courses}
        return _aggregate_in_memory_courses(sessions, course_names)

    async def get_admin_stats(self) -> AdminStatsSnapshot:
        sessions = await self._session_store.list_sessions()
        courses = await self._course_repository.list_courses()
        course_names = {course.id: course.name for course in courses}

        status_counts = _compute_status_counts(Counter(s.status.value for s in sessions))
        stage_durations = _compute_stage_duration_averages(
            [
                _extract_session_stage_durations(
                    status=session.status.value,
                    started_at=session.started_at,
                    completed_at=session.completed_at,
                    preprocessing_telemetry=session.preprocessing_telemetry,
                    state_history=session.state_history,
                    has_conspect_activity=(
                        session.conspect_status is not None or bool(session.execution_trace)
                    ),
                )
                for session in sessions
            ]
        )

        error_counter: Counter[str] = Counter()
        for session in sessions:
            _accumulate_error_counts(
                error_counter,
                status=session.status.value,
                compiler_errors=session.compiler_errors,
                error_message=session.error_message,
            )

        return AdminStatsSnapshot(
            total_sessions=status_counts.total_sessions,
            completed_sessions=status_counts.completed_sessions,
            failed_sessions=status_counts.failed_sessions,
            paused_sessions=status_counts.paused_sessions,
            pending_sessions=status_counts.pending_sessions,
            active_sessions=status_counts.active_sessions,
            success_rate=status_counts.success_rate,
            stage_durations=stage_durations,
            error_breakdown=_format_error_breakdown(error_counter),
            course_distribution=_aggregate_in_memory_courses(sessions, course_names),
        )


def _aggregate_in_memory_courses(
    sessions: Sequence[TaskSession],
    course_names: Mapping[str, str],
) -> list[CourseDistributionItem]:
    buckets: dict[str | None, dict[str, int]] = defaultdict(
        lambda: {"total": 0, "completed": 0, "failed": 0, "paused": 0}
    )
    fallback_names: dict[str, str] = {}

    for session in sessions:
        course_id = session.course_metadata.course_id if session.course_metadata else None
        if course_id is not None and session.course_metadata is not None:
            fallback_names.setdefault(course_id, session.course_metadata.course_title)
        bucket = buckets[course_id]
        bucket["total"] += 1
        if session.status == SessionStatus.COMPLETED:
            bucket["completed"] += 1
        elif session.status == SessionStatus.FAILED:
            bucket["failed"] += 1
        elif session.status == SessionStatus.HITL_PAUSE:
            bucket["paused"] += 1

    items: list[CourseDistributionItem] = []
    for course_id, counts in buckets.items():
        if course_id is None:
            name = UNASSIGNED_COURSE_NAME
        else:
            name = course_names.get(course_id) or fallback_names.get(course_id) or course_id
        items.append(
            CourseDistributionItem(
                course_id=course_id,
                course_name=name,
                total_sessions=counts["total"],
                completed_sessions=counts["completed"],
                failed_sessions=counts["failed"],
                paused_sessions=counts["paused"],
            )
        )
    return _sort_course_distribution(items)


class PostgresAnalyticsRepository:
    """Async SQLAlchemy analytics repository querying ``SessionModel`` and ``CourseModel``."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def get_status_counts(self) -> StatusCounts:
        async with self._session_factory() as db:
            return await self._query_status_counts(db)

    async def get_stage_duration_averages(self) -> StageDurationAverages:
        async with self._session_factory() as db:
            return await self._query_stage_duration_averages(db)

    async def get_error_breakdown(self) -> list[ErrorBreakdownItem]:
        async with self._session_factory() as db:
            return await self._query_error_breakdown(db)

    async def get_course_distribution(self) -> list[CourseDistributionItem]:
        async with self._session_factory() as db:
            return await self._query_course_distribution(db)

    async def get_admin_stats(self) -> AdminStatsSnapshot:
        async with self._session_factory() as db:
            status_counts = await self._query_status_counts(db)
            stage_durations = await self._query_stage_duration_averages(db)
            error_breakdown = await self._query_error_breakdown(db)
            course_distribution = await self._query_course_distribution(db)

        return AdminStatsSnapshot(
            total_sessions=status_counts.total_sessions,
            completed_sessions=status_counts.completed_sessions,
            failed_sessions=status_counts.failed_sessions,
            paused_sessions=status_counts.paused_sessions,
            pending_sessions=status_counts.pending_sessions,
            active_sessions=status_counts.active_sessions,
            success_rate=status_counts.success_rate,
            stage_durations=stage_durations,
            error_breakdown=error_breakdown,
            course_distribution=course_distribution,
        )

    async def _query_status_counts(self, db: AsyncSession) -> StatusCounts:
        stmt = select(SessionModel.status, func.count(SessionModel.session_id)).group_by(
            SessionModel.status
        )
        rows = (await db.execute(stmt)).all()
        counts_by_status = {status: int(count) for status, count in rows}
        return _compute_status_counts(counts_by_status)

    async def _query_stage_duration_averages(self, db: AsyncSession) -> StageDurationAverages:
        stmt = select(
            SessionModel.status,
            SessionModel.started_at,
            SessionModel.completed_at,
            SessionModel.preprocessing_telemetry,
            SessionModel.state_history,
            SessionModel.conspect_status,
            SessionModel.execution_trace,
        )
        rows = (await db.execute(stmt)).all()
        samples = [
            _extract_session_stage_durations(
                status=row.status,
                started_at=row.started_at,
                completed_at=row.completed_at,
                preprocessing_telemetry=row.preprocessing_telemetry,
                state_history=row.state_history or [],
                has_conspect_activity=(
                    row.conspect_status is not None or bool(row.execution_trace)
                ),
            )
            for row in rows
        ]
        return _compute_stage_duration_averages(samples)

    async def _query_error_breakdown(self, db: AsyncSession) -> list[ErrorBreakdownItem]:
        stmt = select(
            SessionModel.status,
            SessionModel.compiler_errors,
            SessionModel.error_message,
        )
        rows = (await db.execute(stmt)).all()
        counter: Counter[str] = Counter()
        for row in rows:
            _accumulate_error_counts(
                counter,
                status=row.status,
                compiler_errors=row.compiler_errors or [],
                error_message=row.error_message,
            )
        return _format_error_breakdown(counter)

    async def _query_course_distribution(self, db: AsyncSession) -> list[CourseDistributionItem]:
        stmt = (
            select(
                SessionModel.course_id,
                CourseModel.name.label("course_name"),
                SessionModel.status,
                func.count(SessionModel.session_id).label("session_count"),
            )
            .outerjoin(CourseModel, SessionModel.course_id == CourseModel.id)
            .group_by(SessionModel.course_id, CourseModel.name, SessionModel.status)
        )
        rows = (await db.execute(stmt)).all()

        buckets: dict[str | None, dict[str, Any]] = {}
        for row in rows:
            course_id: str | None = row.course_id
            bucket = buckets.get(course_id)
            if bucket is None:
                resolved_name = (
                    UNASSIGNED_COURSE_NAME if course_id is None else (row.course_name or course_id)
                )
                bucket = {
                    "course_name": resolved_name,
                    "total": 0,
                    "completed": 0,
                    "failed": 0,
                    "paused": 0,
                }
                buckets[course_id] = bucket

            count = int(row.session_count)
            bucket["total"] += count
            if row.status == SessionStatus.COMPLETED.value:
                bucket["completed"] += count
            elif row.status == SessionStatus.FAILED.value:
                bucket["failed"] += count
            elif row.status == SessionStatus.HITL_PAUSE.value:
                bucket["paused"] += count

        items = [
            CourseDistributionItem(
                course_id=course_id,
                course_name=data["course_name"],
                total_sessions=data["total"],
                completed_sessions=data["completed"],
                failed_sessions=data["failed"],
                paused_sessions=data["paused"],
            )
            for course_id, data in buckets.items()
        ]
        return _sort_course_distribution(items)
