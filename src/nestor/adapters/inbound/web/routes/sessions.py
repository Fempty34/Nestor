"""HTTP endpoints for inspecting sessions, checkpoints, and submitting HITL overrides."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status

from nestor.adapters.inbound.web.schemas import SessionDetailResponse, SessionOverrideRequest
from nestor.pipeline.orchestrator import PipelineOrchestrator
from nestor.pipeline.session import (
    InvalidStateTransitionError,
    SessionAlreadyRunningError,
    SessionNotFoundError,
    SessionStatus,
)

router = APIRouter(prefix="/sessions", tags=["sessions"])


def get_orchestrator(request: Request) -> PipelineOrchestrator:
    """Resolve the shared ``PipelineOrchestrator`` from FastAPI application state."""
    return request.app.state.orchestrator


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
