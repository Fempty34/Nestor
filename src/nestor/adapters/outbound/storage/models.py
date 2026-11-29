"""SQLAlchemy 2.0 ORM models for courses and lecture processing sessions."""

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import DateTime, ForeignKey, Index, LargeBinary, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.types import JSON

from nestor.domain.contracts.dtc import CourseMetadata, LectureDTC
from nestor.pipeline.conspect.state import ConspectStatus, CritiqueReport
from nestor.pipeline.preprocessing import PreprocessingTelemetry
from nestor.pipeline.session import SessionStateEvent, SessionStatus, TaskSession
from nestor.ports.compiler import LatexError

JSON_VARIANT = JSON().with_variant(JSONB(), "postgresql")


def _utcnow() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    """Declarative base for all Nestor SQLAlchemy ORM models."""


class CourseModel(Base):
    """Persistent course catalog record."""

    __tablename__ = "courses"

    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    language: Mapped[str] = mapped_column(String(16), nullable=False, default="en")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
        onupdate=_utcnow,
    )


class SessionModel(Base):
    """Persistent lecture processing session and serialized stage artifacts."""

    __tablename__ = "sessions"
    __table_args__ = (
        Index("ix_sessions_thread_id", "thread_id"),
        Index("ix_sessions_status", "status"),
        Index("ix_sessions_course_id", "course_id"),
        Index("ix_sessions_created_at", "created_at"),
    )

    session_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    thread_id: Mapped[str] = mapped_column(String(255), nullable=False)
    course_id: Mapped[str | None] = mapped_column(
        String(128),
        ForeignKey("courses.id", ondelete="SET NULL"),
        nullable=True,
    )
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    video_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    course_metadata: Mapped[dict[str, Any] | None] = mapped_column(JSON_VARIANT, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    lecture: Mapped[dict[str, Any] | None] = mapped_column(JSON_VARIANT, nullable=True)
    preprocessing_telemetry: Mapped[dict[str, Any] | None] = mapped_column(
        JSON_VARIANT, nullable=True
    )
    conspect_status: Mapped[str | None] = mapped_column(String(32), nullable=True)
    draft_tex: Mapped[str | None] = mapped_column(Text, nullable=True)
    pdf_bytes: Mapped[bytes | None] = mapped_column(LargeBinary, nullable=True)
    critique: Mapped[dict[str, Any] | None] = mapped_column(JSON_VARIANT, nullable=True)
    compiler_errors: Mapped[list[dict[str, Any]]] = mapped_column(
        JSON_VARIANT, nullable=False, default=list
    )
    execution_trace: Mapped[list[str]] = mapped_column(JSON_VARIANT, nullable=False, default=list)
    pending_nodes: Mapped[list[str]] = mapped_column(JSON_VARIANT, nullable=False, default=list)
    human_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    hitl_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    state_history: Mapped[list[dict[str, Any]]] = mapped_column(
        JSON_VARIANT, nullable=False, default=list
    )

    @classmethod
    def from_task_session(cls, session: TaskSession) -> "SessionModel":
        """Construct a new ORM row from an immutable ``TaskSession`` snapshot."""
        model = cls(session_id=session.session_id)
        model.apply_task_session(session)
        return model

    def apply_task_session(self, session: TaskSession) -> None:
        """Synchronize all persistent columns from an immutable ``TaskSession``."""
        self.thread_id = session.thread_id
        self.course_id = session.course_metadata.course_id if session.course_metadata else None
        self.status = session.status.value
        self.video_path = str(session.video_path) if session.video_path is not None else None
        self.course_metadata = (
            session.course_metadata.model_dump(mode="json")
            if session.course_metadata is not None
            else None
        )
        self.created_at = session.created_at
        self.updated_at = session.updated_at
        self.started_at = session.started_at
        self.completed_at = session.completed_at
        self.lecture = session.lecture.model_dump(mode="json") if session.lecture else None
        self.preprocessing_telemetry = (
            session.preprocessing_telemetry.model_dump(mode="json")
            if session.preprocessing_telemetry is not None
            else None
        )
        self.conspect_status = (
            session.conspect_status.value if session.conspect_status is not None else None
        )
        self.draft_tex = session.draft_tex
        self.pdf_bytes = session.pdf_bytes
        self.critique = session.critique.model_dump(mode="json") if session.critique else None
        self.compiler_errors = [err.model_dump(mode="json") for err in session.compiler_errors]
        self.execution_trace = list(session.execution_trace)
        self.pending_nodes = list(session.pending_nodes)
        self.human_notes = session.human_notes
        self.hitl_reason = session.hitl_reason
        self.error_message = session.error_message
        self.state_history = [ev.model_dump(mode="json") for ev in session.state_history]

    def to_task_session(self) -> TaskSession:
        """Reconstruct an immutable ``TaskSession`` domain snapshot from this ORM row."""
        return TaskSession(
            session_id=self.session_id,
            thread_id=self.thread_id,
            status=SessionStatus(self.status),
            video_path=Path(self.video_path) if self.video_path is not None else None,
            course_metadata=(
                CourseMetadata.model_validate(self.course_metadata)
                if self.course_metadata is not None
                else None
            ),
            created_at=self.created_at,
            updated_at=self.updated_at,
            started_at=self.started_at,
            completed_at=self.completed_at,
            lecture=LectureDTC.model_validate(self.lecture) if self.lecture is not None else None,
            preprocessing_telemetry=(
                PreprocessingTelemetry.model_validate(self.preprocessing_telemetry)
                if self.preprocessing_telemetry is not None
                else None
            ),
            conspect_status=(
                ConspectStatus(self.conspect_status) if self.conspect_status is not None else None
            ),
            draft_tex=self.draft_tex,
            pdf_bytes=self.pdf_bytes,
            critique=(
                CritiqueReport.model_validate(self.critique) if self.critique is not None else None
            ),
            compiler_errors=[LatexError.model_validate(err) for err in self.compiler_errors],
            execution_trace=list(self.execution_trace),
            pending_nodes=list(self.pending_nodes),
            human_notes=self.human_notes,
            hitl_reason=self.hitl_reason,
            error_message=self.error_message,
            state_history=[SessionStateEvent.model_validate(ev) for ev in self.state_history],
        )


class RuntimeConfigModel(Base):
    """Persistent key-value override for a whitelisted mutable runtime setting."""

    __tablename__ = "runtime_configs"

    key: Mapped[str] = mapped_column(String(128), primary_key=True)
    value: Mapped[Any] = mapped_column(JSON_VARIANT, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
        onupdate=_utcnow,
    )
    updated_by: Mapped[str | None] = mapped_column(String(128), nullable=True)
