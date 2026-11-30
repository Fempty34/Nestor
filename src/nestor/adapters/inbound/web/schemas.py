"""Pydantic response and WebSocket streaming schemas for the web adapter."""

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from nestor.adapters.inbound.web.logging import LogEntry
from nestor.adapters.outbound.storage.analytics import AdminStatsSnapshot
from nestor.pipeline.conspect.state import (
    AmbiguousMathSection,
    ConspectStatus,
    CritiqueReport,
    DTCBlockOverride,
    HumanOverrideRecord,
)
from nestor.pipeline.orchestrator import CheckpointInspection
from nestor.pipeline.session import SessionStateEvent, SessionStatus, TaskSession
from nestor.ports.compiler import LatexError


class HealthStatus(StrEnum):
    """Canonical service health states."""

    OK = "ok"
    DEGRADED = "degraded"


class HealthResponse(BaseModel):
    """Payload returned by the ``GET /health`` liveness endpoint."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: HealthStatus = Field(default=HealthStatus.OK)
    service: str
    version: str
    environment: str
    compiler_mode: str = Field(default="stub")
    timestamp: datetime
    request_id: str | None = None


class WebSocketEventType(StrEnum):
    """Discriminator values for server-to-client WebSocket stream payloads."""

    SESSION_STATUS = "session_status"
    AGENT_STATE = "agent_state"
    STAGE_PROGRESS = "stage_progress"
    COMPILER_LOG = "compiler_log"
    DRAFT_LATEX_SNAPSHOT = "draft_latex_snapshot"
    LOG = "log"
    ERROR = "error"
    PONG = "pong"


class SessionStatusEvent(BaseModel):
    """Lifecycle status transition event for an orchestrated lecture session."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: Literal[WebSocketEventType.SESSION_STATUS] = WebSocketEventType.SESSION_STATUS
    session_id: str
    status: SessionStatus
    previous_status: SessionStatus | None = None
    conspect_status: ConspectStatus | None = None
    reason: str | None = None
    hitl_reason: str | None = None
    pending_nodes: list[str] = Field(default_factory=list)
    error_message: str | None = None
    has_pdf: bool = False
    execution_trace: list[str] = Field(default_factory=list)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @classmethod
    def from_session(
        cls,
        session: TaskSession,
        *,
        event: SessionStateEvent | None = None,
    ) -> Self:
        """Build a status event from a ``TaskSession`` and optional transition record."""
        latest = event or (session.state_history[-1] if session.state_history else None)
        return cls(
            session_id=session.session_id,
            status=session.status,
            previous_status=latest.from_status if latest is not None else None,
            conspect_status=session.conspect_status,
            reason=latest.reason if latest is not None else None,
            hitl_reason=session.hitl_reason,
            pending_nodes=list(session.pending_nodes),
            error_message=session.error_message,
            has_pdf=bool(session.pdf_bytes),
            execution_trace=list(session.execution_trace),
            timestamp=latest.timestamp if latest is not None else session.updated_at,
        )


class AgentStateEvent(BaseModel):
    """Translated LangGraph node execution event describing agent progress."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: Literal[WebSocketEventType.AGENT_STATE] = WebSocketEventType.AGENT_STATE
    session_id: str
    thread_id: str
    node: str
    conspect_status: ConspectStatus | None = None
    draft_attempts: int | None = None
    max_draft_attempts: int | None = None
    patch_attempts: int | None = None
    max_patch_attempts: int | None = None
    critique_accepted: bool | None = None
    critique_summary: str | None = None
    critique_issues_count: int | None = None
    step_progress: int | None = Field(default=None, ge=0, le=100)
    progress_detail: str | None = None
    error_message: str | None = None
    execution_trace: list[str] = Field(default_factory=list)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


class StageProgressEvent(BaseModel):
    """Granular intra-stage progress update (e.g. preprocessing batch k/N)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: Literal[WebSocketEventType.STAGE_PROGRESS] = WebSocketEventType.STAGE_PROGRESS
    session_id: str
    stage: str
    step_progress: int = Field(ge=0, le=100)
    detail: str | None = None
    batch_index: int | None = Field(default=None, ge=1)
    total_batches: int | None = Field(default=None, ge=1)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


class CompilerLogEvent(BaseModel):
    """Streaming TeX compiler output log and structured diagnostics."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: Literal[WebSocketEventType.COMPILER_LOG] = WebSocketEventType.COMPILER_LOG
    session_id: str
    node: str
    success: bool
    log: str = ""
    errors: list[LatexError] = Field(default_factory=list)
    output_filename: str = "document.pdf"
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


class DraftLatexSnapshotEvent(BaseModel):
    """Live LaTeX source snapshot emitted whenever a node or HITL edit updates ``draft_tex``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: Literal[WebSocketEventType.DRAFT_LATEX_SNAPSHOT] = WebSocketEventType.DRAFT_LATEX_SNAPSHOT
    session_id: str
    node: str
    draft_tex: str
    line_count: int = Field(ge=0)
    draft_attempts: int | None = None
    patch_attempts: int | None = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @classmethod
    def from_tex(
        cls,
        *,
        session_id: str,
        node: str,
        draft_tex: str,
        draft_attempts: int | None = None,
        patch_attempts: int | None = None,
        timestamp: datetime | None = None,
    ) -> Self:
        """Create a LaTeX snapshot event with computed line count."""
        return cls(
            session_id=session_id,
            node=node,
            draft_tex=draft_tex,
            line_count=len(draft_tex.splitlines()),
            draft_attempts=draft_attempts,
            patch_attempts=patch_attempts,
            timestamp=timestamp or datetime.now(UTC),
        )


class WebSocketErrorEvent(BaseModel):
    """Structured error payload sent before closing an invalid WebSocket stream."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: Literal[WebSocketEventType.ERROR] = WebSocketEventType.ERROR
    session_id: str | None = None
    code: str
    detail: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


class WebSocketPongEvent(BaseModel):
    """Keepalive acknowledgement sent in response to client ping frames."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: Literal[WebSocketEventType.PONG] = WebSocketEventType.PONG
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


type StreamEvent = (
    SessionStatusEvent
    | AgentStateEvent
    | StageProgressEvent
    | CompilerLogEvent
    | DraftLatexSnapshotEvent
    | WebSocketErrorEvent
    | WebSocketPongEvent
)


class SessionOverrideRequest(BaseModel):
    """HTTP request payload for submitting HITL overrides, edits, and graph resumption."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    approved: bool = Field(
        default=True,
        description="Approve continuation (True) or reject and fail the session (False).",
    )
    resume: bool = Field(
        default=True,
        description="Immediately resume graph execution (True) or stage edits while paused (False).",
    )
    edited_tex: str | None = Field(
        default=None,
        description="Optional replacement LaTeX source document to inject.",
    )
    block_overrides: list[DTCBlockOverride] = Field(
        default_factory=list,
        description="Targeted corrections for ambiguous or low-confidence DTC blocks.",
    )
    approve_critique: bool = Field(
        default=False,
        description="Manually override a rejected Critic report as accepted.",
    )
    critique_override: CritiqueReport | None = Field(
        default=None,
        description="Explicit replacement CritiqueReport to inject into graph state.",
    )
    human_notes: str | None = Field(
        default=None,
        description="Optional reviewer notes stored on the session and graph state.",
    )
    state_updates: dict[str, Any] | None = Field(
        default=None,
        description="Optional explicit ConspectState key overrides validated against injectable keys.",
    )
    as_node: str | None = Field(
        default=None,
        description="Optional LangGraph node name passed to aupdate_state(..., as_node=...).",
    )
    recompile: bool = Field(
        default=False,
        description="Force LaTeX recompilation when resuming from a post-loop HITL pause.",
    )
    reason: str | None = Field(
        default=None,
        description="Human-readable rationale recorded in session transition history.",
    )
    max_draft_attempts: int = Field(
        default=3,
        ge=1,
        description="Maximum drafting budget if resuming from a post-preprocessing pause.",
    )
    max_patch_attempts: int = Field(
        default=3,
        ge=0,
        description="Maximum compiler patching budget if resuming from a post-preprocessing pause.",
    )

    @model_validator(mode="after")
    def validate_override_combinations(self) -> Self:
        """Reject contradictory approval and critique override flag combinations."""
        if self.approve_critique and self.critique_override is not None:
            msg = "Pass either 'approve_critique=True' or 'critique_override', not both."
            raise ValueError(msg)
        if not self.approved and not self.resume:
            msg = "Rejecting a session ('approved=False') requires 'resume=True'."
            raise ValueError(msg)
        return self


class SessionDetailResponse(BaseModel):
    """Detailed HTTP representation of a session, checkpoint state, and ambiguous math blocks."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    session_id: str
    thread_id: str
    status: SessionStatus
    conspect_status: ConspectStatus | None = None
    is_interrupted: bool = False
    pending_nodes: list[str] = Field(default_factory=list)
    hitl_reason: str | None = None
    draft_tex: str | None = None
    critique: CritiqueReport | None = None
    ambiguous_sections: list[AmbiguousMathSection] = Field(default_factory=list)
    compiler_errors: list[LatexError] = Field(default_factory=list)
    execution_trace: list[str] = Field(default_factory=list)
    human_notes: str | None = None
    human_overrides: list[HumanOverrideRecord] = Field(default_factory=list)
    has_pdf: bool = False
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None
    title: str | None = None
    course_id: str | None = None
    source_name: str | None = None
    pdf_url: str | None = None

    @classmethod
    def from_inspection(cls, inspection: CheckpointInspection) -> Self:
        """Construct an HTTP response model from a ``CheckpointInspection`` snapshot."""
        session = inspection.session
        course_meta = session.course_metadata
        return cls(
            session_id=session.session_id,
            thread_id=session.thread_id,
            status=session.status,
            conspect_status=session.conspect_status,
            is_interrupted=inspection.is_interrupted,
            pending_nodes=list(inspection.pending_nodes or session.pending_nodes),
            hitl_reason=session.hitl_reason,
            draft_tex=inspection.draft_tex,
            critique=inspection.critique,
            ambiguous_sections=list(inspection.ambiguous_sections),
            compiler_errors=list(session.compiler_errors),
            execution_trace=list(session.execution_trace),
            human_notes=inspection.human_notes,
            human_overrides=list(inspection.human_overrides),
            has_pdf=bool(session.pdf_bytes),
            error_message=session.error_message,
            created_at=session.created_at,
            updated_at=session.updated_at,
            started_at=session.started_at,
            completed_at=session.completed_at,
            title=course_meta.lecture_title if course_meta is not None else None,
            course_id=course_meta.course_id if course_meta is not None else None,
            source_name=session.video_path.name if session.video_path is not None else None,
        )


class CourseItem(BaseModel):
    """Course option displayed in the dashboard upload and filter controls."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    name: str = Field(min_length=1)


class CoursesResponse(BaseModel):
    """Payload returned by ``GET /courses``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    courses: list[CourseItem] = Field(default_factory=list)


class AdminLogsResponse(BaseModel):
    """Paginated response returned by ``GET /api/v1/admin/logs``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    items: list[LogEntry] = Field(default_factory=list)
    total: int = Field(ge=0)
    limit: int = Field(ge=1)
    offset: int = Field(ge=0)
    has_more: bool
    buffer_capacity: int = Field(ge=1)


class LogStreamEvent(BaseModel):
    """Real-time structured log record pushed over the admin logs WebSocket."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: Literal[WebSocketEventType.LOG] = WebSocketEventType.LOG
    timestamp: datetime
    level: str
    logger: str
    request_id: str = "-"
    message: str
    exception: str | None = None

    @classmethod
    def from_entry(cls, entry: LogEntry) -> Self:
        """Build a WebSocket log stream event from a buffered ``LogEntry``."""
        return cls(
            timestamp=entry.timestamp,
            level=entry.level,
            logger=entry.logger,
            request_id=entry.request_id,
            message=entry.message,
            exception=entry.exception,
        )


class StageDurationStatsResponse(BaseModel):
    """Average execution durations in seconds for pipeline stages."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    preprocessing_seconds: float | None = Field(default=None, ge=0.0)
    conspect_seconds: float | None = Field(default=None, ge=0.0)
    compile_seconds: float | None = Field(default=None, ge=0.0)


class ErrorBreakdownItemResponse(BaseModel):
    """Error count grouped by diagnostic category."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    category: str = Field(min_length=1)
    count: int = Field(ge=0)


class CourseDistributionItemResponse(BaseModel):
    """Per-course session counts broken down by outcome."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    course_id: str | None = None
    course_name: str = Field(min_length=1)
    total_sessions: int = Field(ge=0)
    completed_sessions: int = Field(ge=0)
    failed_sessions: int = Field(ge=0)
    paused_sessions: int = Field(ge=0)


class AdminStatsResponse(BaseModel):
    """Aggregated lecture processing analytics returned by ``GET /api/v1/admin/stats``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    total_sessions: int = Field(ge=0)
    completed_sessions: int = Field(ge=0)
    failed_sessions: int = Field(ge=0)
    paused_sessions: int = Field(ge=0)
    pending_sessions: int = Field(ge=0)
    active_sessions: int = Field(ge=0)
    success_rate: float = Field(ge=0.0, le=1.0)
    stage_durations: StageDurationStatsResponse
    error_breakdown: list[ErrorBreakdownItemResponse] = Field(default_factory=list)
    course_distribution: list[CourseDistributionItemResponse] = Field(default_factory=list)

    @classmethod
    def from_snapshot(cls, snapshot: AdminStatsSnapshot) -> Self:
        """Build an HTTP response payload from a storage ``AdminStatsSnapshot``."""
        return cls(
            total_sessions=snapshot.total_sessions,
            completed_sessions=snapshot.completed_sessions,
            failed_sessions=snapshot.failed_sessions,
            paused_sessions=snapshot.paused_sessions,
            pending_sessions=snapshot.pending_sessions,
            active_sessions=snapshot.active_sessions,
            success_rate=snapshot.success_rate,
            stage_durations=StageDurationStatsResponse(
                preprocessing_seconds=snapshot.stage_durations.preprocessing_seconds,
                conspect_seconds=snapshot.stage_durations.conspect_seconds,
                compile_seconds=snapshot.stage_durations.compile_seconds,
            ),
            error_breakdown=[
                ErrorBreakdownItemResponse(category=item.category, count=item.count)
                for item in snapshot.error_breakdown
            ],
            course_distribution=[
                CourseDistributionItemResponse(
                    course_id=item.course_id,
                    course_name=item.course_name,
                    total_sessions=item.total_sessions,
                    completed_sessions=item.completed_sessions,
                    failed_sessions=item.failed_sessions,
                    paused_sessions=item.paused_sessions,
                )
                for item in snapshot.course_distribution
            ],
        )
