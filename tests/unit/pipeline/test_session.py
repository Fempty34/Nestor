"""Unit tests for SessionManager, TaskSession, and lifecycle state transitions."""

import asyncio
from pathlib import Path

import pytest
from pydantic import ValidationError

from nestor.domain.contracts.dtc import CourseMetadata, LectureDTC
from nestor.pipeline.session import (
    TERMINAL_SESSION_STATUSES,
    VALID_SESSION_TRANSITIONS,
    InvalidStateTransitionError,
    SessionAlreadyExistsError,
    SessionManager,
    SessionNotFoundError,
    SessionStatus,
    TaskSession,
)


class TestSessionStatusModel:
    """Verifies canonical lifecycle enum members and transition table."""

    def test_lifecycle_enum_contains_expected_states(self) -> None:
        """All six required lifecycle states exist with exact enum names."""
        assert [status.name for status in SessionStatus] == [
            "PENDING",
            "PREPROCESSING",
            "AGENT_LOOP",
            "HITL_PAUSE",
            "COMPLETED",
            "FAILED",
        ]
        assert (
            frozenset({SessionStatus.COMPLETED, SessionStatus.FAILED}) == TERMINAL_SESSION_STATUSES
        )
        assert set(VALID_SESSION_TRANSITIONS.keys()) == set(SessionStatus)


class TestSessionManager:
    """Verifies coroutine-safe CRUD, immutability, and state machine invariants."""

    @pytest.mark.asyncio
    async def test_create_get_list_and_delete_session(
        self, sample_course_metadata: CourseMetadata
    ) -> None:
        """Creating a session initializes PENDING state, timestamps, and history."""
        manager = SessionManager()
        created = await manager.create_session(
            video_path=Path("lectures/calc_01.mp4"),
            course_metadata=sample_course_metadata,
        )

        assert isinstance(created, TaskSession)
        assert created.status == SessionStatus.PENDING
        assert created.thread_id == created.session_id
        assert created.video_path == Path("lectures/calc_01.mp4")
        assert created.course_metadata == sample_course_metadata
        assert created.started_at is None
        assert created.completed_at is None
        assert created.is_terminal is False
        assert len(created.state_history) == 1
        assert created.state_history[0].from_status is None
        assert created.state_history[0].to_status == SessionStatus.PENDING

        fetched = await manager.get_session(created.session_id)
        assert fetched == created

        with pytest.raises(ValidationError):
            fetched.status = SessionStatus.COMPLETED  # type: ignore[misc]

        listed = await manager.list_sessions()
        assert listed == [created]
        assert await manager.list_sessions(status=SessionStatus.PENDING) == [created]
        assert await manager.list_sessions(status=SessionStatus.COMPLETED) == []

        await manager.delete_session(created.session_id)
        with pytest.raises(SessionNotFoundError):
            await manager.get_session(created.session_id)

    @pytest.mark.asyncio
    async def test_create_session_rejects_blank_or_duplicate_ids(self) -> None:
        """Duplicate or blank session/thread IDs raise explicit errors."""
        manager = SessionManager()

        with pytest.raises(ValueError, match="session_id"):
            await manager.create_session(session_id="   ")

        with pytest.raises(ValueError, match="thread_id"):
            await manager.create_session(session_id="sess-1", thread_id=" ")

        await manager.create_session(session_id="sess-1")
        with pytest.raises(SessionAlreadyExistsError):
            await manager.create_session(session_id="sess-1")

    @pytest.mark.asyncio
    async def test_valid_lifecycle_transitions_and_audit_trail(
        self, synthetic_lecture: LectureDTC
    ) -> None:
        """Full lifecycle transitions record timestamps, artifacts, and clean HITL exit."""
        manager = SessionManager()
        session = await manager.create_session(session_id="sess-lifecycle")

        s1 = await manager.transition(
            session.session_id,
            SessionStatus.PREPROCESSING,
            reason="Starting media preprocessing",
        )
        assert s1.status == SessionStatus.PREPROCESSING
        assert s1.started_at is not None
        assert s1.completed_at is None

        s2 = await manager.transition(
            session.session_id,
            SessionStatus.AGENT_LOOP,
            reason="DTC assembled",
            lecture=synthetic_lecture,
        )
        assert s2.status == SessionStatus.AGENT_LOOP
        assert s2.lecture == synthetic_lecture
        assert s2.started_at == s1.started_at

        s3 = await manager.transition(
            session.session_id,
            SessionStatus.HITL_PAUSE,
            reason="Low confidence fragment",
            hitl_reason="Block #2 below threshold",
            draft_tex=r"\documentclass{article}\begin{document}x\end{document}",
        )
        assert s3.status == SessionStatus.HITL_PAUSE
        assert s3.hitl_reason == "Block #2 below threshold"

        s4 = await manager.transition(
            session.session_id,
            SessionStatus.AGENT_LOOP,
            reason="Recompiling edited LaTeX",
        )
        assert s4.status == SessionStatus.AGENT_LOOP
        assert s4.hitl_reason is None

        s5 = await manager.transition(
            session.session_id,
            SessionStatus.COMPLETED,
            reason="Compiled cleanly",
            pdf_bytes=b"%PDF-1.4\n%%EOF",
        )
        assert s5.status == SessionStatus.COMPLETED
        assert s5.is_terminal is True
        assert s5.completed_at is not None
        assert s5.pdf_bytes == b"%PDF-1.4\n%%EOF"
        assert [event.to_status for event in s5.state_history] == [
            SessionStatus.PENDING,
            SessionStatus.PREPROCESSING,
            SessionStatus.AGENT_LOOP,
            SessionStatus.HITL_PAUSE,
            SessionStatus.AGENT_LOOP,
            SessionStatus.COMPLETED,
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("initial_path", "forbidden_target"),
        [
            ([], SessionStatus.COMPLETED),
            ([], SessionStatus.HITL_PAUSE),
            ([SessionStatus.PREPROCESSING], SessionStatus.COMPLETED),
            (
                [SessionStatus.PREPROCESSING, SessionStatus.AGENT_LOOP, SessionStatus.COMPLETED],
                SessionStatus.AGENT_LOOP,
            ),
            ([SessionStatus.FAILED], SessionStatus.PREPROCESSING),
        ],
    )
    async def test_invalid_state_transitions_raise(
        self,
        initial_path: list[SessionStatus],
        forbidden_target: SessionStatus,
    ) -> None:
        """Disallowed transitions raise InvalidStateTransitionError without mutating state."""
        manager = SessionManager()
        session = await manager.create_session(session_id="sess-invalid")
        for step in initial_path:
            session = await manager.transition(session.session_id, step)

        with pytest.raises(InvalidStateTransitionError) as exc_info:
            await manager.transition(session.session_id, forbidden_target)

        assert exc_info.value.from_status == session.status
        assert exc_info.value.to_status == forbidden_target
        current = await manager.get_session(session.session_id)
        assert current.status == session.status

    @pytest.mark.asyncio
    async def test_concurrent_session_updates_are_serialized_safely(self) -> None:
        """Concurrent creations and transitions maintain consistent in-memory registry."""
        manager = SessionManager()
        ids = [f"concurrent-{idx}" for idx in range(20)]

        await asyncio.gather(*(manager.create_session(session_id=sid) for sid in ids))
        await asyncio.gather(*(manager.transition(sid, SessionStatus.PREPROCESSING) for sid in ids))
        await asyncio.gather(*(manager.transition(sid, SessionStatus.AGENT_LOOP) for sid in ids))
        results = await asyncio.gather(
            *(
                manager.transition(sid, SessionStatus.COMPLETED, pdf_bytes=b"%PDF-1.4\n%%EOF")
                for sid in ids
            )
        )

        assert len(results) == 20
        assert all(session.status == SessionStatus.COMPLETED for session in results)
        assert len(await manager.list_sessions(status=SessionStatus.COMPLETED)) == 20


class TestStringifiedEnumRegression:
    """Regression tests ensuring stringified StrEnum fields never raise AttributeError."""

    def test_invalid_state_transition_error_accepts_stringified_statuses(self) -> None:
        """Formatting InvalidStateTransitionError works when statuses are plain strings."""
        err = InvalidStateTransitionError(
            session_id="sess-str-enum",
            from_status="preprocessing",  # type: ignore[arg-type]
            to_status="completed",  # type: ignore[arg-type]
        )
        assert "preprocessing -> completed." in str(err)

    def test_session_model_serialization_accepts_stringified_enum_fields(self) -> None:
        """SessionModel.from_task_session handles deserialized stringified enum fields."""
        from datetime import UTC, datetime

        from nestor.adapters.outbound.storage.models import SessionModel
        from nestor.pipeline.session import TaskSession

        now = datetime.now(UTC)
        session = TaskSession(
            session_id="sess-str-fields",
            thread_id="thread-str-fields",
            created_at=now,
            updated_at=now,
        ).model_copy(
            update={
                "status": "preprocessing",
                "conspect_status": "drafting",
            }
        )

        row = SessionModel.from_task_session(session)
        assert row.status == "preprocessing"
        assert row.conspect_status == "drafting"

    def test_conspect_node_formatters_accept_stringified_enum_fields(self) -> None:
        """Critic, drafting, and patcher formatters handle stringified severity/kind fields."""
        from nestor.pipeline.conspect.nodes.critic import _format_prior_critiques
        from nestor.pipeline.conspect.nodes.drafting import _format_critique_section
        from nestor.pipeline.conspect.nodes.patcher import format_compiler_diagnostics
        from nestor.pipeline.conspect.state import CritiqueIssue, CritiqueReport
        from nestor.ports.compiler import LatexError

        issue = CritiqueIssue.model_construct(
            category="math",
            severity="error",  # type: ignore[arg-type]
            description="Missing closing brace",
            line=12,
        )
        report = CritiqueReport.model_construct(
            accepted=False,
            summary="Needs fix",
            issues=[issue],
        )
        err = LatexError.model_construct(
            kind="syntax",  # type: ignore[arg-type]
            message="Undefined control sequence",
            line=12,
        )

        assert "[ERROR]" in _format_prior_critiques([report])
        assert "[ERROR]" in _format_critique_section(report, "draft")
        assert "[syntax]" in format_compiler_diagnostics([err], "")
