"""WebSocket streaming routes for real-time pipeline progress and LaTeX snapshots."""

import asyncio
import contextlib
import json
import logging
from typing import Annotated

from fastapi import APIRouter, Depends, Query, WebSocket, WebSocketDisconnect

from nestor.adapters.inbound.web.broadcaster import EventBroadcaster
from nestor.adapters.inbound.web.schemas import (
    CompilerLogEvent,
    DraftLatexSnapshotEvent,
    SessionStatusEvent,
    StreamEvent,
    WebSocketErrorEvent,
    WebSocketPongEvent,
)
from nestor.pipeline.orchestrator import PipelineOrchestrator
from nestor.pipeline.session import TERMINAL_SESSION_STATUSES, SessionNotFoundError, TaskSession

logger = logging.getLogger(__name__)

router = APIRouter(tags=["streaming"])

WS_CLOSE_NORMAL = 1000
WS_CLOSE_SESSION_NOT_FOUND = 4404


def get_orchestrator(websocket: WebSocket) -> PipelineOrchestrator:
    """Resolve the shared ``PipelineOrchestrator`` from FastAPI application state."""
    return websocket.app.state.orchestrator


def get_broadcaster(websocket: WebSocket) -> EventBroadcaster:
    """Resolve the shared ``EventBroadcaster`` from FastAPI application state."""
    return websocket.app.state.broadcaster


def _build_initial_snapshot(session: TaskSession) -> list[StreamEvent]:
    """Build baseline snapshot events when no buffered broadcaster history exists."""
    events: list[StreamEvent] = [SessionStatusEvent.from_session(session)]
    if session.draft_tex:
        events.append(
            DraftLatexSnapshotEvent.from_tex(
                session_id=session.session_id,
                node="snapshot",
                draft_tex=session.draft_tex,
            )
        )
    if session.compiler_errors:
        events.append(
            CompilerLogEvent(
                session_id=session.session_id,
                node="snapshot",
                success=False,
                log="",
                errors=list(session.compiler_errors),
            )
        )
    return events


def _is_ping_message(raw_message: str) -> bool:
    """Return True if a client text frame represents a keepalive ping."""
    stripped = raw_message.strip()
    if stripped.lower() == "ping":
        return True
    try:
        parsed = json.loads(stripped)
    except ValueError:
        return False
    return isinstance(parsed, dict) and parsed.get("type") == "ping"


async def _stream_live_events(
    websocket: WebSocket,
    queue: asyncio.Queue[StreamEvent],
    *,
    close_on_complete: bool,
) -> None:
    """Concurrently push queued stream events and monitor client frames/disconnects."""
    queue_task: asyncio.Task[StreamEvent] = asyncio.create_task(queue.get())
    receive_task: asyncio.Task[str] = asyncio.create_task(websocket.receive_text())

    try:
        while True:
            done, _ = await asyncio.wait(
                {queue_task, receive_task},
                return_when=asyncio.FIRST_COMPLETED,
            )

            if queue_task in done:
                event = queue_task.result()
                await websocket.send_text(event.model_dump_json())
                if (
                    close_on_complete
                    and isinstance(event, SessionStatusEvent)
                    and event.status in TERMINAL_SESSION_STATUSES
                ):
                    await websocket.close(code=WS_CLOSE_NORMAL, reason="Session terminated")
                    break
                queue_task = asyncio.create_task(queue.get())

            if receive_task in done:
                try:
                    client_message = receive_task.result()
                except WebSocketDisconnect:
                    break
                if _is_ping_message(client_message):
                    await websocket.send_text(WebSocketPongEvent().model_dump_json())
                receive_task = asyncio.create_task(websocket.receive_text())
    finally:
        for pending in (queue_task, receive_task):
            if not pending.done():
                pending.cancel()
            with contextlib.suppress(asyncio.CancelledError, WebSocketDisconnect, Exception):
                await pending


@router.websocket("/ws/sessions/{session_id}")
async def stream_session_events(
    websocket: WebSocket,
    session_id: str,
    orchestrator: Annotated[PipelineOrchestrator, Depends(get_orchestrator)],
    broadcaster: Annotated[EventBroadcaster, Depends(get_broadcaster)],
    replay: Annotated[bool, Query()] = True,
    close_on_complete: Annotated[bool, Query()] = True,
) -> None:
    """Stream agent state transitions, compiler logs, and live LaTeX drafts for a session."""
    await websocket.accept()

    try:
        session = await orchestrator.get_session(session_id)
    except SessionNotFoundError:
        error_event = WebSocketErrorEvent(
            session_id=session_id,
            code="session_not_found",
            detail=f"Session '{session_id}' was not found.",
        )
        with contextlib.suppress(WebSocketDisconnect):
            await websocket.send_text(error_event.model_dump_json())
            await websocket.close(code=WS_CLOSE_SESSION_NOT_FOUND, reason="Session not found")
        return

    try:
        async with broadcaster.subscribe(session_id, replay=replay) as (buffered, queue):
            if buffered:
                initial_events = buffered
                latest_status = next(
                    (ev.status for ev in reversed(buffered) if isinstance(ev, SessionStatusEvent)),
                    session.status,
                )
            else:
                current_session = await orchestrator.get_session(session_id)
                initial_events = _build_initial_snapshot(current_session)
                latest_status = current_session.status

            for event in initial_events:
                await websocket.send_text(event.model_dump_json())

            if close_on_complete and latest_status in TERMINAL_SESSION_STATUSES:
                await websocket.close(code=WS_CLOSE_NORMAL, reason="Session terminated")
                return

            await _stream_live_events(
                websocket,
                queue,
                close_on_complete=close_on_complete,
            )
    except WebSocketDisconnect:
        logger.debug("WebSocket client disconnected from session '%s'", session_id)
