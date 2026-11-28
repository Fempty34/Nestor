"""Pydantic response and WebSocket streaming schemas for the web adapter."""

from datetime import UTC, datetime
from enum import StrEnum
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field

from nestor.pipeline.conspect.state import ConspectStatus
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
    timestamp: datetime
    request_id: str | None = None


class WebSocketEventType(StrEnum):
    """Discriminator values for server-to-client WebSocket stream payloads."""

    SESSION_STATUS = "session_status"
    AGENT_STATE = "agent_state"
    COMPILER_LOG = "compiler_log"
    DRAFT_LATEX_SNAPSHOT = "draft_latex_snapshot"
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
            error_message=session.error_message,
            has_pdf=session.pdf_bytes is not None,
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
    patch_attempts: int | None = None
    critique_accepted: bool | None = None
    critique_summary: str | None = None
    critique_issues_count: int | None = None
    error_message: str | None = None
    execution_trace: list[str] = Field(default_factory=list)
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
    | CompilerLogEvent
    | DraftLatexSnapshotEvent
    | WebSocketErrorEvent
    | WebSocketPongEvent
)
