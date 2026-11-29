"""Task session management and lifecycle state machine for pipeline orchestration."""

import asyncio
import uuid
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from nestor.domain.contracts.dtc import CourseMetadata, LectureDTC
from nestor.pipeline.conspect.state import ConspectStatus, CritiqueReport
from nestor.pipeline.preprocessing import PreprocessingTelemetry
from nestor.ports.compiler import LatexError

_UNSET: Any = object()


class SessionStatus(StrEnum):
    """Canonical lifecycle states for an orchestrated lecture processing session."""

    PENDING = "pending"
    PREPROCESSING = "preprocessing"
    AGENT_LOOP = "agent_loop"
    HITL_PAUSE = "hitl_pause"
    COMPLETED = "completed"
    FAILED = "failed"


TERMINAL_SESSION_STATUSES: frozenset[SessionStatus] = frozenset(
    {
        SessionStatus.COMPLETED,
        SessionStatus.FAILED,
    }
)

VALID_SESSION_TRANSITIONS: dict[SessionStatus, frozenset[SessionStatus]] = {
    SessionStatus.PENDING: frozenset(
        {
            SessionStatus.PREPROCESSING,
            SessionStatus.AGENT_LOOP,
            SessionStatus.FAILED,
        }
    ),
    SessionStatus.PREPROCESSING: frozenset(
        {
            SessionStatus.AGENT_LOOP,
            SessionStatus.HITL_PAUSE,
            SessionStatus.FAILED,
        }
    ),
    SessionStatus.AGENT_LOOP: frozenset(
        {
            SessionStatus.HITL_PAUSE,
            SessionStatus.COMPLETED,
            SessionStatus.FAILED,
        }
    ),
    SessionStatus.HITL_PAUSE: frozenset(
        {
            SessionStatus.AGENT_LOOP,
            SessionStatus.COMPLETED,
            SessionStatus.FAILED,
        }
    ),
    SessionStatus.COMPLETED: frozenset(),
    SessionStatus.FAILED: frozenset(),
}


class SessionError(RuntimeError):
    """Base exception for session lifecycle and storage errors."""


class SessionNotFoundError(SessionError):
    """Raised when a requested session ID does not exist."""

    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        super().__init__(f"Session '{session_id}' was not found.")


class SessionAlreadyExistsError(SessionError):
    """Raised when attempting to create a session with an existing ID."""

    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        super().__init__(f"Session '{session_id}' already exists.")


class SessionAlreadyRunningError(SessionError):
    """Raised when attempting to dispatch or resume an already active session."""

    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        super().__init__(f"Session '{session_id}' already has an active execution task.")


class InvalidStateTransitionError(SessionError):
    """Raised when a lifecycle transition violates the session state machine."""

    def __init__(
        self,
        session_id: str,
        from_status: SessionStatus,
        to_status: SessionStatus,
    ) -> None:
        self.session_id = session_id
        self.from_status = from_status
        self.to_status = to_status
        super().__init__(
            f"Invalid lifecycle transition for session '{session_id}': "
            f"{from_status.value} -> {to_status.value}."
        )


class SessionStateEvent(BaseModel):
    """Immutable audit entry recording a single lifecycle state transition."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    from_status: SessionStatus | None = Field(
        default=None,
        description="Previous session status, or None for initial session creation.",
    )
    to_status: SessionStatus = Field(
        description="Target session status entered at this transition.",
    )
    timestamp: datetime = Field(
        description="UTC timestamp when the transition occurred.",
    )
    reason: str | None = Field(
        default=None,
        description="Optional human-readable explanation for the transition.",
    )


class TaskSession(BaseModel):
    """Immutable snapshot of a lecture processing task session and its artifacts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    session_id: str = Field(min_length=1, description="Unique identifier for this session.")
    thread_id: str = Field(
        min_length=1,
        description="LangGraph checkpointer thread identifier associated with this session.",
    )
    status: SessionStatus = Field(
        default=SessionStatus.PENDING,
        description="Current lifecycle state of the processing session.",
    )
    video_path: Path | None = Field(
        default=None,
        description="Input lecture video path when started from raw media.",
    )
    course_metadata: CourseMetadata | None = Field(
        default=None,
        description="Optional institutional course metadata attached to the session.",
    )
    created_at: datetime = Field(description="UTC timestamp when the session was created.")
    updated_at: datetime = Field(description="UTC timestamp of the latest session update.")
    started_at: datetime | None = Field(
        default=None,
        description="UTC timestamp when active processing began.",
    )
    completed_at: datetime | None = Field(
        default=None,
        description="UTC timestamp when the session reached a terminal state.",
    )
    lecture: LectureDTC | None = Field(
        default=None,
        description="Canonical DTC lecture contract produced or supplied for this session.",
    )
    preprocessing_telemetry: PreprocessingTelemetry | None = Field(
        default=None,
        description="Structured timing and media extraction metrics from preprocessing.",
    )
    conspect_status: ConspectStatus | None = Field(
        default=None,
        description="Latest status reported by the LangGraph conspect contour.",
    )
    draft_tex: str | None = Field(
        default=None,
        description="Latest generated or human-edited LaTeX source document.",
    )
    pdf_bytes: bytes | None = Field(
        default=None,
        description="Compiled PDF binary artifact when compilation succeeded.",
    )
    critique: CritiqueReport | None = Field(
        default=None,
        description="Latest Critic agent review report.",
    )
    compiler_errors: list[LatexError] = Field(
        default_factory=list,
        description="Parsed LaTeX diagnostics from the latest failed compilation.",
    )
    execution_trace: list[str] = Field(
        default_factory=list,
        description="Ordered trace of executed conspect graph nodes.",
    )
    pending_nodes: list[str] = Field(
        default_factory=list,
        description="Next LangGraph node(s) awaiting execution when paused at an interrupt.",
    )
    human_notes: str | None = Field(
        default=None,
        description="Latest reviewer notes submitted during Human-in-the-Loop review.",
    )
    hitl_reason: str | None = Field(
        default=None,
        description="Explanation of why the session is paused for Human-in-the-Loop review.",
    )
    error_message: str | None = Field(
        default=None,
        description="Terminal diagnostic when the session fails.",
    )
    state_history: list[SessionStateEvent] = Field(
        default_factory=list,
        description="Chronological audit trail of lifecycle state transitions.",
    )

    @property
    def is_terminal(self) -> bool:
        """Return True if the session has reached COMPLETED or FAILED."""
        return self.status in TERMINAL_SESSION_STATUSES


@runtime_checkable
class SessionStore(Protocol):
    """Structural contract for in-memory and persistent task session stores."""

    async def create_session(
        self,
        *,
        session_id: str | None = None,
        thread_id: str | None = None,
        video_path: Path | str | None = None,
        course_metadata: CourseMetadata | None = None,
        lecture: LectureDTC | None = None,
    ) -> TaskSession: ...

    async def get_session(self, session_id: str) -> TaskSession: ...

    async def list_sessions(
        self,
        *,
        status: SessionStatus | None = None,
    ) -> list[TaskSession]: ...

    async def transition(
        self,
        session_id: str,
        to_status: SessionStatus,
        *,
        reason: str | None = None,
        lecture: LectureDTC | None = _UNSET,
        preprocessing_telemetry: PreprocessingTelemetry | None = _UNSET,
        conspect_status: ConspectStatus | None = _UNSET,
        draft_tex: str | None = _UNSET,
        pdf_bytes: bytes | None = _UNSET,
        critique: CritiqueReport | None = _UNSET,
        compiler_errors: list[LatexError] | None = _UNSET,
        execution_trace: list[str] | None = _UNSET,
        pending_nodes: list[str] | None = _UNSET,
        human_notes: str | None = _UNSET,
        hitl_reason: str | None = _UNSET,
        error_message: str | None = _UNSET,
    ) -> TaskSession: ...

    async def update_hitl_artifacts(
        self,
        session_id: str,
        *,
        lecture: LectureDTC | None = _UNSET,
        draft_tex: str | None = _UNSET,
        critique: CritiqueReport | None = _UNSET,
        human_notes: str | None = _UNSET,
        pending_nodes: list[str] | None = _UNSET,
    ) -> TaskSession: ...

    async def reset_for_retry(
        self,
        session_id: str,
        *,
        video_path: Path | str | None = _UNSET,
        course_metadata: CourseMetadata | None = _UNSET,
        reason: str | None = None,
    ) -> TaskSession: ...

    async def delete_session(self, session_id: str) -> None: ...


def build_initial_session(
    *,
    session_id: str | None = None,
    thread_id: str | None = None,
    video_path: Path | str | None = None,
    course_metadata: CourseMetadata | None = None,
    lecture: LectureDTC | None = None,
) -> TaskSession:
    """Validate identifiers and construct a new ``TaskSession`` in ``PENDING`` state."""
    resolved_id = str(uuid.uuid4()) if session_id is None else session_id.strip()
    if not resolved_id:
        msg = "session_id must be a non-empty string."
        raise ValueError(msg)

    resolved_thread_id = resolved_id if thread_id is None else thread_id.strip()
    if not resolved_thread_id:
        msg = "thread_id must be a non-empty string."
        raise ValueError(msg)

    resolved_video_path = Path(video_path) if video_path is not None else None
    now = datetime.now(UTC)

    return TaskSession(
        session_id=resolved_id,
        thread_id=resolved_thread_id,
        status=SessionStatus.PENDING,
        video_path=resolved_video_path,
        course_metadata=course_metadata,
        created_at=now,
        updated_at=now,
        lecture=lecture,
        state_history=[
            SessionStateEvent(
                from_status=None,
                to_status=SessionStatus.PENDING,
                timestamp=now,
                reason="Session created",
            )
        ],
    )


def apply_session_transition(
    current: TaskSession,
    to_status: SessionStatus,
    *,
    reason: str | None = None,
    lecture: LectureDTC | None = _UNSET,
    preprocessing_telemetry: PreprocessingTelemetry | None = _UNSET,
    conspect_status: ConspectStatus | None = _UNSET,
    draft_tex: str | None = _UNSET,
    pdf_bytes: bytes | None = _UNSET,
    critique: CritiqueReport | None = _UNSET,
    compiler_errors: list[LatexError] | None = _UNSET,
    execution_trace: list[str] | None = _UNSET,
    pending_nodes: list[str] | None = _UNSET,
    human_notes: str | None = _UNSET,
    hitl_reason: str | None = _UNSET,
    error_message: str | None = _UNSET,
) -> TaskSession:
    """Validate a lifecycle transition and return the updated immutable ``TaskSession``."""
    allowed = VALID_SESSION_TRANSITIONS[current.status]
    if to_status not in allowed:
        raise InvalidStateTransitionError(current.session_id, current.status, to_status)

    now = datetime.now(UTC)
    updates: dict[str, Any] = {
        "status": to_status,
        "updated_at": now,
        "state_history": [
            *current.state_history,
            SessionStateEvent(
                from_status=current.status,
                to_status=to_status,
                timestamp=now,
                reason=reason,
            ),
        ],
    }

    if current.started_at is None and to_status != SessionStatus.PENDING:
        updates["started_at"] = now
    if to_status in TERMINAL_SESSION_STATUSES:
        updates["completed_at"] = now

    optional_fields: dict[str, Any] = {
        "lecture": lecture,
        "preprocessing_telemetry": preprocessing_telemetry,
        "conspect_status": conspect_status,
        "draft_tex": draft_tex,
        "pdf_bytes": pdf_bytes,
        "critique": critique,
        "compiler_errors": compiler_errors,
        "execution_trace": execution_trace,
        "pending_nodes": pending_nodes,
        "human_notes": human_notes,
        "hitl_reason": hitl_reason,
        "error_message": error_message,
    }
    for field_name, field_value in optional_fields.items():
        if field_value is not _UNSET:
            updates[field_name] = (
                list(field_value)
                if field_name in {"compiler_errors", "execution_trace", "pending_nodes"}
                and field_value is not None
                else field_value
            )

    if to_status != SessionStatus.HITL_PAUSE and hitl_reason is _UNSET:
        updates["hitl_reason"] = None
    if to_status != SessionStatus.HITL_PAUSE and pending_nodes is _UNSET:
        updates["pending_nodes"] = []
    if to_status == SessionStatus.COMPLETED and error_message is _UNSET:
        updates["error_message"] = None

    return current.model_copy(update=updates)


def apply_hitl_artifact_updates(
    current: TaskSession,
    *,
    lecture: LectureDTC | None = _UNSET,
    draft_tex: str | None = _UNSET,
    critique: CritiqueReport | None = _UNSET,
    human_notes: str | None = _UNSET,
    pending_nodes: list[str] | None = _UNSET,
) -> TaskSession:
    """Validate HITL pause state and return a ``TaskSession`` with updated staged artifacts."""
    if current.status != SessionStatus.HITL_PAUSE:
        raise InvalidStateTransitionError(
            current.session_id,
            current.status,
            SessionStatus.HITL_PAUSE,
        )

    updates: dict[str, Any] = {"updated_at": datetime.now(UTC)}
    for field_name, field_value in (
        ("lecture", lecture),
        ("draft_tex", draft_tex),
        ("critique", critique),
        ("human_notes", human_notes),
        ("pending_nodes", pending_nodes),
    ):
        if field_value is not _UNSET:
            updates[field_name] = (
                list(field_value)
                if field_name == "pending_nodes" and field_value is not None
                else field_value
            )

    return current.model_copy(update=updates)


def apply_retry_reset(
    current: TaskSession,
    *,
    video_path: Path | str | None = _UNSET,
    course_metadata: CourseMetadata | None = _UNSET,
    reason: str | None = None,
) -> TaskSession:
    """Validate ``FAILED`` state and return a reset ``TaskSession`` with a fresh thread ID."""
    if current.status != SessionStatus.FAILED:
        raise InvalidStateTransitionError(
            current.session_id,
            current.status,
            SessionStatus.PENDING,
        )

    now = datetime.now(UTC)
    resolved_video_path = (
        Path(video_path)
        if video_path is not _UNSET and video_path is not None
        else (None if video_path is None else current.video_path)
    )
    resolved_metadata = (
        course_metadata if course_metadata is not _UNSET else current.course_metadata
    )
    fresh_thread_id = f"{current.session_id}-retry-{uuid.uuid4().hex[:8]}"
    return current.model_copy(
        update={
            "thread_id": fresh_thread_id,
            "status": SessionStatus.PENDING,
            "video_path": resolved_video_path,
            "course_metadata": resolved_metadata,
            "updated_at": now,
            "started_at": None,
            "completed_at": None,
            "lecture": None if resolved_video_path is not None else current.lecture,
            "preprocessing_telemetry": None,
            "conspect_status": None,
            "draft_tex": None,
            "pdf_bytes": None,
            "critique": None,
            "compiler_errors": [],
            "execution_trace": [],
            "pending_nodes": [],
            "human_notes": None,
            "hitl_reason": None,
            "error_message": None,
            "state_history": [
                *current.state_history,
                SessionStateEvent(
                    from_status=current.status,
                    to_status=SessionStatus.PENDING,
                    timestamp=now,
                    reason=reason or "Session reset for retry",
                ),
            ],
        }
    )


class SessionManager:
    """Coroutine-safe in-memory manager for task session creation and lifecycle transitions."""

    def __init__(self) -> None:
        self._sessions: dict[str, TaskSession] = {}
        self._lock = asyncio.Lock()

    async def create_session(
        self,
        *,
        session_id: str | None = None,
        thread_id: str | None = None,
        video_path: Path | str | None = None,
        course_metadata: CourseMetadata | None = None,
        lecture: LectureDTC | None = None,
    ) -> TaskSession:
        """Create and register a new session initialized in ``SessionStatus.PENDING``.

        Args:
            session_id: Optional caller-supplied unique ID; generated as UUID4 if omitted.
            thread_id: Optional LangGraph checkpointer thread ID; defaults to ``session_id``.
            video_path: Optional path to the lecture video file.
            course_metadata: Optional institutional metadata override.
            lecture: Optional pre-assembled ``LectureDTC`` when bypassing preprocessing.

        Returns:
            Newly created immutable ``TaskSession`` snapshot.
        """
        session = build_initial_session(
            session_id=session_id,
            thread_id=thread_id,
            video_path=video_path,
            course_metadata=course_metadata,
            lecture=lecture,
        )

        async with self._lock:
            if session.session_id in self._sessions:
                raise SessionAlreadyExistsError(session.session_id)
            self._sessions[session.session_id] = session

        return session

    async def get_session(self, session_id: str) -> TaskSession:
        """Fetch the current immutable snapshot for ``session_id``."""
        async with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                raise SessionNotFoundError(session_id)
            return session

    async def list_sessions(
        self,
        *,
        status: SessionStatus | None = None,
    ) -> list[TaskSession]:
        """List registered sessions in creation order, optionally filtered by status."""
        async with self._lock:
            sessions = list(self._sessions.values())

        if status is not None:
            return [session for session in sessions if session.status == status]
        return sessions

    async def transition(
        self,
        session_id: str,
        to_status: SessionStatus,
        *,
        reason: str | None = None,
        lecture: LectureDTC | None = _UNSET,
        preprocessing_telemetry: PreprocessingTelemetry | None = _UNSET,
        conspect_status: ConspectStatus | None = _UNSET,
        draft_tex: str | None = _UNSET,
        pdf_bytes: bytes | None = _UNSET,
        critique: CritiqueReport | None = _UNSET,
        compiler_errors: list[LatexError] | None = _UNSET,
        execution_trace: list[str] | None = _UNSET,
        pending_nodes: list[str] | None = _UNSET,
        human_notes: str | None = _UNSET,
        hitl_reason: str | None = _UNSET,
        error_message: str | None = _UNSET,
    ) -> TaskSession:
        """Atomically transition a session to ``to_status`` and attach stage artifacts.

        Validates the transition against ``VALID_SESSION_TRANSITIONS`` and appends a
        ``SessionStateEvent`` to ``state_history``.
        """
        async with self._lock:
            current = self._sessions.get(session_id)
            if current is None:
                raise SessionNotFoundError(session_id)

            updated = apply_session_transition(
                current,
                to_status,
                reason=reason,
                lecture=lecture,
                preprocessing_telemetry=preprocessing_telemetry,
                conspect_status=conspect_status,
                draft_tex=draft_tex,
                pdf_bytes=pdf_bytes,
                critique=critique,
                compiler_errors=compiler_errors,
                execution_trace=execution_trace,
                pending_nodes=pending_nodes,
                human_notes=human_notes,
                hitl_reason=hitl_reason,
                error_message=error_message,
            )
            self._sessions[session_id] = updated
            return updated

    async def update_hitl_artifacts(
        self,
        session_id: str,
        *,
        lecture: LectureDTC | None = _UNSET,
        draft_tex: str | None = _UNSET,
        critique: CritiqueReport | None = _UNSET,
        human_notes: str | None = _UNSET,
        pending_nodes: list[str] | None = _UNSET,
    ) -> TaskSession:
        """Update staged artifacts on a session currently paused in ``HITL_PAUSE``."""
        async with self._lock:
            current = self._sessions.get(session_id)
            if current is None:
                raise SessionNotFoundError(session_id)
            updated = apply_hitl_artifact_updates(
                current,
                lecture=lecture,
                draft_tex=draft_tex,
                critique=critique,
                human_notes=human_notes,
                pending_nodes=pending_nodes,
            )
            self._sessions[session_id] = updated
            return updated

    async def reset_for_retry(
        self,
        session_id: str,
        *,
        video_path: Path | str | None = _UNSET,
        course_metadata: CourseMetadata | None = _UNSET,
        reason: str | None = None,
    ) -> TaskSession:
        """Reset a ``FAILED`` session back to ``PENDING`` with a fresh checkpointer thread."""
        async with self._lock:
            current = self._sessions.get(session_id)
            if current is None:
                raise SessionNotFoundError(session_id)
            updated = apply_retry_reset(
                current,
                video_path=video_path,
                course_metadata=course_metadata,
                reason=reason,
            )
            self._sessions[session_id] = updated
            return updated

    async def delete_session(self, session_id: str) -> None:
        """Remove a session record from the in-memory store."""
        async with self._lock:
            if session_id not in self._sessions:
                raise SessionNotFoundError(session_id)
            del self._sessions[session_id]
