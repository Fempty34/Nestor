"""Endpoint tests for GET /api/v1/admin/stats."""

from datetime import UTC, datetime, timedelta

from fastapi.testclient import TestClient

from nestor.adapters.inbound.web.app import create_app
from nestor.adapters.inbound.web.settings import Environment, WebServerSettings
from nestor.adapters.outbound.storage.analytics import (
    AdminStatsSnapshot,
    CourseDistributionItem,
    ErrorBreakdownItem,
    StageDurationAverages,
)
from nestor.domain.contracts.dtc import CourseMetadata
from nestor.pipeline.preprocessing import PreprocessingTelemetry
from nestor.pipeline.session import (
    SessionManager,
    SessionStateEvent,
    SessionStatus,
    TaskSession,
)
from nestor.ports.compiler import LatexError, LatexErrorKind


def _make_client(**kwargs: object) -> TestClient:
    settings = WebServerSettings(
        _env_file=None,  # type: ignore[call-arg]
        environment=Environment.TEST,
    )
    app = create_app(settings=settings, **kwargs)  # type: ignore[arg-type]
    return TestClient(app)


def test_get_admin_stats_empty_state() -> None:
    """GET /api/v1/admin/stats returns zeroed metrics when no sessions exist."""
    with _make_client() as client:
        response = client.get("/api/v1/admin/stats")

    assert response.status_code == 200
    payload = response.json()
    assert payload == {
        "total_sessions": 0,
        "completed_sessions": 0,
        "failed_sessions": 0,
        "paused_sessions": 0,
        "pending_sessions": 0,
        "active_sessions": 0,
        "success_rate": 0.0,
        "stage_durations": {
            "preprocessing_seconds": None,
            "conspect_seconds": None,
            "compile_seconds": None,
        },
        "error_breakdown": [],
        "course_distribution": [],
    }


def test_get_admin_stats_aggregates_in_memory_sessions() -> None:
    """GET /api/v1/admin/stats aggregates sessions from the default InMemoryAnalyticsRepository."""
    client = _make_client()
    session_manager = client.app.state.orchestrator.session_manager  # type: ignore[attr-defined]
    assert isinstance(session_manager, SessionManager)

    t0 = datetime(2026, 2, 1, 12, 0, 0, tzinfo=UTC)
    meta = CourseMetadata(
        course_id="math-analysis",
        course_title="Mathematical Analysis",
        lecture_title="Measure Theory",
        language="en",
    )

    session_manager._sessions["s1"] = TaskSession(
        session_id="s1",
        thread_id="t1",
        status=SessionStatus.COMPLETED,
        course_metadata=meta,
        created_at=t0,
        updated_at=t0 + timedelta(seconds=20),
        started_at=t0,
        completed_at=t0 + timedelta(seconds=20),
        preprocessing_telemetry=PreprocessingTelemetry(
            total_duration_seconds=6.0,
            audio_stage_duration_seconds=2.0,
            video_stage_duration_seconds=2.0,
            extraction_stage_duration_seconds=2.0,
            processed_frame_count=4,
            audio_segment_count=1,
            batch_count=1,
            extracted_block_count=2,
        ),
        state_history=[
            SessionStateEvent(
                from_status=SessionStatus.PREPROCESSING,
                to_status=SessionStatus.AGENT_LOOP,
                timestamp=t0 + timedelta(seconds=6),
                reason="Starting conspect agent loop",
            ),
            SessionStateEvent(
                from_status=SessionStatus.AGENT_LOOP,
                to_status=SessionStatus.COMPLETED,
                timestamp=t0 + timedelta(seconds=20),
                reason="Pipeline completed successfully",
            ),
        ],
    )
    session_manager._sessions["s2"] = TaskSession(
        session_id="s2",
        thread_id="t2",
        status=SessionStatus.FAILED,
        course_metadata=meta,
        created_at=t0,
        updated_at=t0 + timedelta(seconds=5),
        compiler_errors=[
            LatexError(
                message="Missing package",
                line=1,
                kind=LatexErrorKind.PACKAGE_NOT_FOUND,
            )
        ],
    )

    with client:
        response = client.get("/api/v1/admin/stats")

    assert response.status_code == 200
    payload = response.json()
    assert payload["total_sessions"] == 2
    assert payload["completed_sessions"] == 1
    assert payload["failed_sessions"] == 1
    assert payload["success_rate"] == 0.5
    assert payload["stage_durations"] == {
        "preprocessing_seconds": 6.0,
        "conspect_seconds": 14.0,
        "compile_seconds": None,
    }
    assert payload["error_breakdown"] == [{"category": "package_not_found", "count": 1}]
    assert payload["course_distribution"] == [
        {
            "course_id": "math-analysis",
            "course_name": "Mathematical Analysis",
            "total_sessions": 2,
            "completed_sessions": 1,
            "failed_sessions": 1,
            "paused_sessions": 0,
        }
    ]


def test_get_admin_stats_uses_injected_analytics_repository() -> None:
    """GET /api/v1/admin/stats delegates to an injected AnalyticsRepository."""

    class _StubAnalyticsRepo:
        async def get_status_counts(self) -> object:
            raise NotImplementedError

        async def get_stage_duration_averages(self) -> StageDurationAverages:
            raise NotImplementedError

        async def get_error_breakdown(self) -> list[ErrorBreakdownItem]:
            raise NotImplementedError

        async def get_course_distribution(self) -> list[CourseDistributionItem]:
            raise NotImplementedError

        async def get_admin_stats(self) -> AdminStatsSnapshot:
            return AdminStatsSnapshot(
                total_sessions=10,
                completed_sessions=8,
                failed_sessions=1,
                paused_sessions=1,
                pending_sessions=0,
                active_sessions=0,
                success_rate=0.8889,
                stage_durations=StageDurationAverages(
                    preprocessing_seconds=11.5,
                    conspect_seconds=22.5,
                    compile_seconds=4.2,
                ),
                error_breakdown=[ErrorBreakdownItem(category="syntax", count=3)],
                course_distribution=[
                    CourseDistributionItem(
                        course_id="discrete-math",
                        course_name="Discrete Math",
                        total_sessions=10,
                        completed_sessions=8,
                        failed_sessions=1,
                        paused_sessions=1,
                    )
                ],
            )

    with _make_client(analytics_repository=_StubAnalyticsRepo()) as client:
        response = client.get("/api/v1/admin/stats")

    assert response.status_code == 200
    data = response.json()
    assert data["total_sessions"] == 10
    assert data["success_rate"] == 0.8889
    assert data["stage_durations"]["compile_seconds"] == 4.2
    assert data["course_distribution"][0]["course_id"] == "discrete-math"
