"""HTTP endpoints for uploading, inspecting, retrying, and downloading session artifacts."""

import re
import uuid
from pathlib import Path
from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    status,
)

from nestor.adapters.inbound.web.broadcaster import EventBroadcaster
from nestor.adapters.inbound.web.runtime import resolve_course_name
from nestor.adapters.inbound.web.schemas import SessionDetailResponse, SessionOverrideRequest
from nestor.domain.contracts.dtc import CourseMetadata
from nestor.pipeline.orchestrator import PipelineOrchestrator
from nestor.pipeline.session import (
    InvalidStateTransitionError,
    SessionAlreadyRunningError,
    SessionNotFoundError,
    SessionStatus,
)

router = APIRouter(prefix="/sessions", tags=["sessions"])

SUPPORTED_VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".mkv", ".mov", ".webm"})
_UPLOAD_CHUNK_SIZE = 65536


def get_orchestrator(request: Request) -> PipelineOrchestrator:
    """Resolve the shared ``PipelineOrchestrator`` from FastAPI application state."""
    return request.app.state.orchestrator


def get_broadcaster(request: Request) -> EventBroadcaster:
    """Resolve the shared ``EventBroadcaster`` from FastAPI application state."""
    return request.app.state.broadcaster


def get_upload_dir(request: Request) -> Path:
    """Resolve the managed upload directory from FastAPI application state."""
    upload_dir: Path = request.app.state.upload_dir
    upload_dir.mkdir(parents=True, exist_ok=True)
    return upload_dir


def _sanitize_filename(filename: str | None) -> str:
    base_name = Path(filename or "lecture.mp4").name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base_name).strip("._")
    return cleaned or "lecture.mp4"


def _derive_lecture_title(filename: str, explicit_title: str | None) -> str:
    if explicit_title and explicit_title.strip():
        return explicit_title.strip()
    stem = Path(filename).stem.replace("_", " ").replace("-", " ").strip()
    return stem or "Untitled Lecture"


async def _persist_uploaded_video(
    upload: UploadFile,
    *,
    upload_dir: Path,
    session_id: str,
) -> tuple[Path, str]:
    safe_name = _sanitize_filename(upload.filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in SUPPORTED_VIDEO_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_VIDEO_EXTENSIONS))
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Unsupported video format '{ext or 'unknown'}'. Allowed extensions: {allowed}.",
        )

    session_dir = upload_dir / f"{session_id}_{uuid.uuid4().hex[:6]}"
    session_dir.mkdir(parents=True, exist_ok=True)
    dest_path = session_dir / safe_name
    total_bytes = 0
    try:
        with dest_path.open("wb") as out_file:
            while chunk := await upload.read(_UPLOAD_CHUNK_SIZE):
                total_bytes += len(chunk)
                out_file.write(chunk)
    except Exception:
        dest_path.unlink(missing_ok=True)
        raise
    finally:
        await upload.close()

    if total_bytes == 0:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Uploaded lecture video file is empty.",
        )

    return dest_path, safe_name


@router.get(
    "",
    response_model=list[SessionDetailResponse],
    status_code=status.HTTP_200_OK,
    summary="List pipeline sessions",
)
async def list_sessions(
    orchestrator: Annotated[PipelineOrchestrator, Depends(get_orchestrator)],
    status_filter: Annotated[SessionStatus | None, Query(alias="status")] = None,
) -> list[SessionDetailResponse]:
    """List tracked lecture processing sessions, optionally filtered by lifecycle status."""
    sessions = await orchestrator.list_sessions(status=status_filter)
    inspections = [
        await orchestrator.get_checkpoint_inspection(session.session_id) for session in sessions
    ]
    return [SessionDetailResponse.from_inspection(item) for item in inspections]


@router.post(
    "",
    response_model=SessionDetailResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload lecture video and dispatch processing pipeline",
)
async def create_session(
    request: Request,
    orchestrator: Annotated[PipelineOrchestrator, Depends(get_orchestrator)],
    upload_dir: Annotated[Path, Depends(get_upload_dir)],
    file: Annotated[UploadFile, File(...)],
    course_id: Annotated[str, Form()] = "math-analysis",
    title: Annotated[str | None, Form()] = None,
) -> SessionDetailResponse:
    """Persist uploaded lecture video and asynchronously dispatch pipeline execution."""
    session_id = str(uuid.uuid4())
    dest_path, safe_name = await _persist_uploaded_video(
        file,
        upload_dir=upload_dir,
        session_id=session_id,
    )
    resolved_course_id = course_id.strip() or "math-analysis"
    course_repo = getattr(request.app.state, "course_repository", None)
    course_record = await course_repo.get_course(resolved_course_id) if course_repo else None
    course_title = (
        course_record.name if course_record is not None else resolve_course_name(resolved_course_id)
    )
    metadata = CourseMetadata(
        course_id=resolved_course_id,
        course_title=course_title,
        lecture_title=_derive_lecture_title(safe_name, title),
        language=course_record.language if course_record is not None else "en",
    )
    session = await orchestrator.dispatch(
        dest_path,
        course_metadata=metadata,
        session_id=session_id,
    )
    inspection = await orchestrator.get_checkpoint_inspection(session.session_id)
    return SessionDetailResponse.from_inspection(inspection)


@router.get(
    "/{session_id}",
    response_model=SessionDetailResponse,
    status_code=status.HTTP_200_OK,
    summary="Inspect session state, checkpoint, and ambiguous math sections",
)
async def get_session_detail(
    session_id: str,
    orchestrator: Annotated[PipelineOrchestrator, Depends(get_orchestrator)],
) -> SessionDetailResponse:
    """Return full session status, pending LangGraph nodes, and ambiguous math sections."""
    try:
        inspection = await orchestrator.get_checkpoint_inspection(session_id)
    except SessionNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    return SessionDetailResponse.from_inspection(inspection)


@router.get(
    "/{session_id}/pdf",
    status_code=status.HTTP_200_OK,
    summary="Download compiled PDF artifact for a completed session",
)
async def download_session_pdf(
    session_id: str,
    orchestrator: Annotated[PipelineOrchestrator, Depends(get_orchestrator)],
) -> Response:
    """Serve compiled PDF bytes for a session when compilation has succeeded."""
    try:
        session = await orchestrator.get_session(session_id)
    except SessionNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    if not session.pdf_bytes:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Compiled PDF is not available for session '{session_id}'.",
        )
    if not session.pdf_bytes.startswith(b"%PDF-"):
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Stored PDF artifact for session '{session_id}' has an invalid PDF header.",
        )

    raw_title = (
        session.course_metadata.lecture_title
        if session.course_metadata and session.course_metadata.lecture_title
        else session.session_id
    )
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_title).strip("._") or session.session_id
    return Response(
        content=session.pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'inline; filename="{safe_stem}.pdf"'},
    )


@router.post(
    "/{session_id}/retry",
    response_model=SessionDetailResponse,
    status_code=status.HTTP_200_OK,
    summary="Retry a failed pipeline session",
)
async def retry_session(
    session_id: str,
    orchestrator: Annotated[PipelineOrchestrator, Depends(get_orchestrator)],
    broadcaster: Annotated[EventBroadcaster, Depends(get_broadcaster)],
) -> SessionDetailResponse:
    """Reset a failed session back to pending and re-dispatch pipeline execution."""
    try:
        existing = await orchestrator.get_session(session_id)
        if existing.status != SessionStatus.FAILED:
            raise InvalidStateTransitionError(
                session_id,
                existing.status,
                SessionStatus.PENDING,
            )
        await broadcaster.clear_session(session_id)
        updated = await orchestrator.retry_session(session_id)
        inspection = await orchestrator.get_checkpoint_inspection(updated.session_id)
    except SessionNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except (InvalidStateTransitionError, SessionAlreadyRunningError) as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc

    return SessionDetailResponse.from_inspection(inspection)


@router.post(
    "/{session_id}/replace",
    response_model=SessionDetailResponse,
    status_code=status.HTTP_200_OK,
    summary="Replace source video on a failed session and restart pipeline",
)
async def replace_session_video(
    session_id: str,
    orchestrator: Annotated[PipelineOrchestrator, Depends(get_orchestrator)],
    broadcaster: Annotated[EventBroadcaster, Depends(get_broadcaster)],
    upload_dir: Annotated[Path, Depends(get_upload_dir)],
    file: Annotated[UploadFile, File(...)],
) -> SessionDetailResponse:
    """Replace the video recording on a failed session and restart preprocessing."""
    try:
        existing = await orchestrator.get_session(session_id)
    except SessionNotFoundError as exc:
        await file.close()
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    if existing.status != SessionStatus.FAILED:
        await file.close()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"Session '{session_id}' is in '{existing.status!s}' state; "
                "only failed sessions can replace source videos."
            ),
        )

    dest_path, _ = await _persist_uploaded_video(
        file,
        upload_dir=upload_dir,
        session_id=session_id,
    )
    try:
        await broadcaster.clear_session(session_id)
        updated = await orchestrator.retry_session(
            session_id,
            video_path=dest_path,
        )
        inspection = await orchestrator.get_checkpoint_inspection(updated.session_id)
    except (InvalidStateTransitionError, SessionAlreadyRunningError) as exc:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc

    return SessionDetailResponse.from_inspection(inspection)


@router.post(
    "/{session_id}/overrides",
    response_model=SessionDetailResponse,
    status_code=status.HTTP_200_OK,
    summary="Submit HITL overrides/edits and optionally resume graph execution",
)
async def submit_session_overrides(
    session_id: str,
    payload: SessionOverrideRequest,
    orchestrator: Annotated[PipelineOrchestrator, Depends(get_orchestrator)],
) -> SessionDetailResponse:
    """Inject manual LaTeX/DTC/critique overrides into checkpoint state and resume or stage."""
    try:
        if payload.resume:
            updated = await orchestrator.resume_session(
                session_id,
                approved=payload.approved,
                edited_tex=payload.edited_tex,
                recompile=payload.recompile,
                reason=payload.reason,
                max_draft_attempts=payload.max_draft_attempts,
                max_patch_attempts=payload.max_patch_attempts,
                block_overrides=payload.block_overrides or None,
                approve_critique=payload.approve_critique,
                critique_override=payload.critique_override,
                human_notes=payload.human_notes,
                state_updates=payload.state_updates,
                as_node=payload.as_node,
            )
        else:
            updated = await orchestrator.inject_overrides(
                session_id,
                edited_tex=payload.edited_tex,
                block_overrides=payload.block_overrides or None,
                approve_critique=payload.approve_critique,
                critique_override=payload.critique_override,
                human_notes=payload.human_notes,
                state_updates=payload.state_updates,
                as_node=payload.as_node,
                reason=payload.reason,
            )
        inspection = await orchestrator.get_checkpoint_inspection(updated.session_id)
    except SessionNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except (InvalidStateTransitionError, SessionAlreadyRunningError) as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc

    return SessionDetailResponse.from_inspection(inspection)


@router.post(
    "/{session_id}/cancel",
    response_model=SessionDetailResponse,
    status_code=status.HTTP_200_OK,
    summary="Cancel an active or paused pipeline session",
)
async def cancel_session(
    session_id: str,
    orchestrator: Annotated[PipelineOrchestrator, Depends(get_orchestrator)],
) -> SessionDetailResponse:
    """Cancel an active, pending, or paused session and mark it failed."""
    try:
        updated = await orchestrator.cancel_session(
            session_id,
            reason="Session cancelled by user.",
        )
        inspection = await orchestrator.get_checkpoint_inspection(updated.session_id)
    except SessionNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except InvalidStateTransitionError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc

    return SessionDetailResponse.from_inspection(inspection)


@router.delete(
    "/{session_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a session and its associated artifacts",
)
async def delete_session(
    session_id: str,
    orchestrator: Annotated[PipelineOrchestrator, Depends(get_orchestrator)],
    broadcaster: Annotated[EventBroadcaster, Depends(get_broadcaster)],
    upload_dir: Annotated[Path, Depends(get_upload_dir)],
) -> Response:
    """Cancel any active task, delete the session record, and clear event history."""
    try:
        await orchestrator.delete_session(session_id, upload_dir=upload_dir)
    except SessionNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    await broadcaster.clear_session(session_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
