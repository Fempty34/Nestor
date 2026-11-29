"""Admin HTTP and WebSocket endpoints for querying and tailing structured logs."""

import asyncio
import contextlib
import logging
from typing import Annotated, Literal

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from starlette.requests import HTTPConnection

from nestor.adapters.inbound.web.auth import require_admin_access
from nestor.adapters.inbound.web.logging import LogEntry, RingBufferLogHandler
from nestor.adapters.inbound.web.routes.ws import _is_ping_message
from nestor.adapters.inbound.web.schemas import (
    AdminLogsResponse,
    LogStreamEvent,
    WebSocketErrorEvent,
    WebSocketPongEvent,
)
from nestor.adapters.inbound.web.settings import LogLevel

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/admin/logs",
    tags=["admin"],
    dependencies=[Depends(require_admin_access)],
)

WS_CLOSE_INVALID_FILTER = 4422
_VALID_LEVELS: frozenset[str] = frozenset(lvl.value for lvl in LogLevel)


def get_log_buffer(connection: HTTPConnection) -> RingBufferLogHandler:
    """Resolve the shared ``RingBufferLogHandler`` from FastAPI application state."""
    return connection.app.state.log_buffer


def _normalize_optional_text(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def _normalize_level(raw_level: str | None) -> str | None:
    cleaned = _normalize_optional_text(raw_level)
    if cleaned is None:
        return None
    upper = cleaned.upper()
    if upper not in _VALID_LEVELS:
        allowed = ", ".join(sorted(_VALID_LEVELS))
        msg = f"Unsupported log level '{raw_level}'. Allowed levels: {allowed}."
        raise ValueError(msg)
    return upper


@router.get(
    "",
    response_model=AdminLogsResponse,
    status_code=status.HTTP_200_OK,
    summary="Query buffered structured application and pipeline logs",
)
async def list_admin_logs(
    log_buffer: Annotated[RingBufferLogHandler, Depends(get_log_buffer)],
    level: Annotated[str | None, Query(description="Filter by exact log level.")] = None,
    logger_name: Annotated[
        str | None,
        Query(alias="logger", description="Case-insensitive substring filter on logger name."),
    ] = None,
    request_id: Annotated[str | None, Query(description="Filter by exact request_id.")] = None,
    search: Annotated[
        str | None,
        Query(description="Case-insensitive substring search in message and exception."),
    ] = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    order: Annotated[Literal["asc", "desc"], Query()] = "desc",
) -> AdminLogsResponse:
    """Return filtered, paginated structured log records from the in-memory ring buffer."""
    try:
        resolved_level = _normalize_level(level)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc

    resolved_logger = _normalize_optional_text(logger_name)
    resolved_request_id = _normalize_optional_text(request_id)
    resolved_search = _normalize_optional_text(search)

    items, total = log_buffer.query(
        level=resolved_level,
        logger=resolved_logger,
        request_id=resolved_request_id,
        search=resolved_search,
        limit=limit,
        offset=offset,
        descending=(order == "desc"),
    )
    return AdminLogsResponse(
        items=items,
        total=total,
        limit=limit,
        offset=offset,
        has_more=(offset + len(items) < total),
        buffer_capacity=log_buffer.capacity,
    )


async def _stream_live_logs(
    websocket: WebSocket,
    queue: asyncio.Queue[LogEntry],
    *,
    level: str | None,
    logger_name: str | None,
    request_id: str | None,
    search: str | None,
) -> None:
    """Push matching live log entries to the WebSocket client until disconnect."""
    queue_task: asyncio.Task[LogEntry] = asyncio.create_task(queue.get())
    receive_task: asyncio.Task[str] = asyncio.create_task(websocket.receive_text())

    try:
        while True:
            done, _ = await asyncio.wait(
                {queue_task, receive_task},
                return_when=asyncio.FIRST_COMPLETED,
            )

            if queue_task in done:
                entry = queue_task.result()
                if entry.matches(
                    level=level,
                    logger=logger_name,
                    request_id=request_id,
                    search=search,
                ):
                    await websocket.send_text(LogStreamEvent.from_entry(entry).model_dump_json())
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


@router.websocket("/ws")
async def stream_admin_logs(
    websocket: WebSocket,
    log_buffer: Annotated[RingBufferLogHandler, Depends(get_log_buffer)],
    level: Annotated[str | None, Query()] = None,
    logger_name: Annotated[str | None, Query(alias="logger")] = None,
    request_id: Annotated[str | None, Query()] = None,
    search: Annotated[str | None, Query()] = None,
    tail: Annotated[int, Query(ge=0, le=1000)] = 50,
) -> None:
    """Stream recent and live structured log records to the admin UI over WebSocket."""
    await websocket.accept()

    try:
        resolved_level = _normalize_level(level)
    except ValueError as exc:
        error_event = WebSocketErrorEvent(
            session_id="admin-logs",
            code="invalid_filter",
            detail=str(exc),
        )
        with contextlib.suppress(WebSocketDisconnect):
            await websocket.send_text(error_event.model_dump_json())
            await websocket.close(code=WS_CLOSE_INVALID_FILTER, reason="Invalid log filter")
        return

    resolved_logger = _normalize_optional_text(logger_name)
    resolved_request_id = _normalize_optional_text(request_id)
    resolved_search = _normalize_optional_text(search)

    try:
        async with log_buffer.subscribe(
            tail=tail,
            level=resolved_level,
            logger=resolved_logger,
            request_id=resolved_request_id,
            search=resolved_search,
        ) as (initial, queue):
            for entry in initial:
                await websocket.send_text(LogStreamEvent.from_entry(entry).model_dump_json())

            await _stream_live_logs(
                websocket,
                queue,
                level=resolved_level,
                logger_name=resolved_logger,
                request_id=resolved_request_id,
                search=resolved_search,
            )
    except WebSocketDisconnect:
        logger.debug("Admin logs WebSocket client disconnected")
