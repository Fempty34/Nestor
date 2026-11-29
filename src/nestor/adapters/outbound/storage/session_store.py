"""PostgreSQL-backed session manager implementing the ``SessionStore`` protocol."""

from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from nestor.adapters.outbound.storage.models import CourseModel, SessionModel
from nestor.domain.contracts.dtc import CourseMetadata, LectureDTC
from nestor.pipeline.conspect.state import ConspectStatus, CritiqueReport
from nestor.pipeline.preprocessing import PreprocessingTelemetry
from nestor.pipeline.session import (
    _UNSET,
    SessionAlreadyExistsError,
    SessionNotFoundError,
    SessionStatus,
    TaskSession,
    apply_hitl_artifact_updates,
    apply_retry_reset,
    apply_session_transition,
    build_initial_session,
)
from nestor.ports.compiler import LatexError


class PostgresSessionManager:
    """Async PostgreSQL implementation of ``SessionStore`` using SQLAlchemy + asyncpg."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def _ensure_course_exists(
        self,
        db: AsyncSession,
        course_metadata: CourseMetadata | None,
    ) -> None:
        if course_metadata is None:
            return
        now = datetime.now(UTC)
        stmt = (
            pg_insert(CourseModel)
            .values(
                id=course_metadata.course_id,
                name=course_metadata.course_title,
                language=course_metadata.language,
                created_at=now,
                updated_at=now,
            )
            .on_conflict_do_nothing(index_elements=[CourseModel.id])
        )
        await db.execute(stmt)

    async def create_session(
        self,
        *,
        session_id: str | None = None,
        thread_id: str | None = None,
        video_path: Path | str | None = None,
        course_metadata: CourseMetadata | None = None,
        lecture: LectureDTC | None = None,
    ) -> TaskSession:
        """Create and persist a new session initialized in ``SessionStatus.PENDING``."""
        session = build_initial_session(
            session_id=session_id,
            thread_id=thread_id,
            video_path=video_path,
            course_metadata=course_metadata,
            lecture=lecture,
        )

        async with self._session_factory() as db:
            await self._ensure_course_exists(db, course_metadata)
            row = SessionModel.from_task_session(session)
            db.add(row)
            try:
                await db.commit()
            except IntegrityError as exc:
                await db.rollback()
                raise SessionAlreadyExistsError(session.session_id) from exc

        return session

    async def get_session(self, session_id: str) -> TaskSession:
        """Fetch the current immutable snapshot for ``session_id``."""
        async with self._session_factory() as db:
            row = await db.get(SessionModel, session_id)
            if row is None:
                raise SessionNotFoundError(session_id)
            return row.to_task_session()

    async def list_sessions(
        self,
        *,
        status: SessionStatus | None = None,
    ) -> list[TaskSession]:
        """List persisted sessions in creation order, optionally filtered by status."""
        async with self._session_factory() as db:
            stmt = select(SessionModel).order_by(SessionModel.created_at.asc())
            if status is not None:
                stmt = stmt.where(SessionModel.status == status.value)
            result = await db.execute(stmt)
            return [row.to_task_session() for row in result.scalars().all()]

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
        """Atomically transition a persisted session using ``SELECT ... FOR UPDATE``."""
        async with self._session_factory() as db:
            stmt = (
                select(SessionModel).where(SessionModel.session_id == session_id).with_for_update()
            )
            row = (await db.execute(stmt)).scalar_one_or_none()
            if row is None:
                raise SessionNotFoundError(session_id)

            updated = apply_session_transition(
                row.to_task_session(),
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
            row.apply_task_session(updated)
            await db.commit()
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
        """Atomically update staged HITL artifacts on a paused session."""
        async with self._session_factory() as db:
            stmt = (
                select(SessionModel).where(SessionModel.session_id == session_id).with_for_update()
            )
            row = (await db.execute(stmt)).scalar_one_or_none()
            if row is None:
                raise SessionNotFoundError(session_id)

            updated = apply_hitl_artifact_updates(
                row.to_task_session(),
                lecture=lecture,
                draft_tex=draft_tex,
                critique=critique,
                human_notes=human_notes,
                pending_nodes=pending_nodes,
            )
            row.apply_task_session(updated)
            await db.commit()
            return updated

    async def reset_for_retry(
        self,
        session_id: str,
        *,
        video_path: Path | str | None = _UNSET,
        course_metadata: CourseMetadata | None = _UNSET,
        reason: str | None = None,
    ) -> TaskSession:
        """Atomically reset a ``FAILED`` session back to ``PENDING`` for retry."""
        async with self._session_factory() as db:
            stmt = (
                select(SessionModel).where(SessionModel.session_id == session_id).with_for_update()
            )
            row = (await db.execute(stmt)).scalar_one_or_none()
            if row is None:
                raise SessionNotFoundError(session_id)

            updated = apply_retry_reset(
                row.to_task_session(),
                video_path=video_path,
                course_metadata=course_metadata,
                reason=reason,
            )
            await self._ensure_course_exists(db, updated.course_metadata)
            row.apply_task_session(updated)
            await db.commit()
            return updated

    async def delete_session(self, session_id: str) -> None:
        """Delete a persisted session record by ID."""
        async with self._session_factory() as db:
            row = await db.get(SessionModel, session_id)
            if row is None:
                raise SessionNotFoundError(session_id)
            await db.delete(row)
            await db.commit()
