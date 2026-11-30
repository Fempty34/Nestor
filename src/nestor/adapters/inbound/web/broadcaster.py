"""Event broadcaster translating LangGraph node updates into WebSocket stream events."""

import asyncio
import contextlib
import logging
from collections import deque
from collections.abc import AsyncIterator, Mapping
from datetime import UTC, datetime
from typing import Any

from nestor.adapters.inbound.web.schemas import (
    AgentStateEvent,
    CompilerLogEvent,
    DraftLatexSnapshotEvent,
    SessionStatusEvent,
    StageProgressEvent,
    StreamEvent,
)
from nestor.pipeline.conspect.state import ConspectStatus, CritiqueReport
from nestor.pipeline.session import SessionStateEvent, TaskSession
from nestor.ports.compiler import CompilationResult, LatexError

logger = logging.getLogger(__name__)


class EventBroadcaster:
    """In-memory pub/sub broadcaster translating pipeline events for WebSocket clients.

    Implements ``PipelineEventObserver`` without leaking FastAPI/Starlette types into
    core orchestration. Maintains bounded per-subscriber queues so slow clients never
    stall LangGraph execution, plus a bounded per-session replay history for clients
    connecting shortly after pipeline dispatch.
    """

    def __init__(
        self,
        *,
        max_queue_size: int = 256,
        history_limit: int = 200,
    ) -> None:
        if max_queue_size < 1:
            msg = f"max_queue_size must be >= 1, got {max_queue_size}."
            raise ValueError(msg)
        if history_limit < 0:
            msg = f"history_limit must be >= 0, got {history_limit}."
            raise ValueError(msg)

        self._max_queue_size = max_queue_size
        self._history_limit = history_limit
        self._subscribers: dict[str, set[asyncio.Queue[StreamEvent]]] = {}
        self._history: dict[str, deque[StreamEvent]] = {}
        self._lock = asyncio.Lock()

    def subscriber_count(self, session_id: str | None = None) -> int:
        """Return active WebSocket subscriber count for one session or across all sessions."""
        if session_id is not None:
            return len(self._subscribers.get(session_id, ()))
        return sum(len(queues) for queues in self._subscribers.values())

    async def clear_session(self, session_id: str) -> None:
        """Drop retained replay history for a completed or deleted session."""
        async with self._lock:
            self._history.pop(session_id, None)

    async def on_session_transition(
        self,
        session: TaskSession,
        event: SessionStateEvent,
    ) -> None:
        """Translate a session lifecycle transition into a ``SessionStatusEvent``."""
        status_event = SessionStatusEvent.from_session(session, event=event)
        await self.publish(session.session_id, status_event)

    async def on_graph_node_update(
        self,
        session_id: str,
        thread_id: str,
        node_name: str,
        state_update: Mapping[str, Any],
    ) -> None:
        """Translate a LangGraph node update and broadcast resulting stream events."""
        events = self.translate_node_update(
            session_id=session_id,
            thread_id=thread_id,
            node_name=node_name,
            state_update=state_update,
        )
        if events:
            await self.publish(session_id, *events)

    async def on_stage_progress(
        self,
        session_id: str,
        stage: str,
        progress: int,
        detail: str | None = None,
        *,
        batch_index: int | None = None,
        total_batches: int | None = None,
    ) -> None:
        """Broadcast a granular intra-stage progress update to WebSocket subscribers."""
        event = StageProgressEvent(
            session_id=session_id,
            stage=stage,
            step_progress=max(0, min(100, progress)),
            detail=detail,
            batch_index=batch_index,
            total_batches=total_batches,
        )
        await self.publish(session_id, event)

    def translate_node_update(
        self,
        *,
        session_id: str,
        thread_id: str,
        node_name: str,
        state_update: Mapping[str, Any],
    ) -> list[StreamEvent]:
        """Convert a raw LangGraph node state update into typed client stream events."""
        now = datetime.now(UTC)
        events: list[StreamEvent] = []

        conspect_status = _coerce_conspect_status(state_update.get("status"))
        critique_accepted, critique_summary, critique_issues_count = _extract_critique_fields(
            state_update.get("critique")
        )
        raw_trace = state_update.get("execution_trace")
        execution_trace = [str(item) for item in raw_trace] if isinstance(raw_trace, list) else []
        draft_attempts = _coerce_optional_int(state_update.get("draft_attempts"))
        max_draft_attempts = _coerce_optional_int(state_update.get("max_draft_attempts"))
        patch_attempts = _coerce_optional_int(state_update.get("patch_attempts"))
        max_patch_attempts = _coerce_optional_int(state_update.get("max_patch_attempts"))
        raw_error = state_update.get("error_message")

        compiler_event = _extract_compiler_event(
            session_id=session_id,
            node_name=node_name,
            state_update=state_update,
            timestamp=now,
        )
        step_progress, progress_detail = _compute_node_step_progress(
            node_name=node_name,
            draft_attempts=draft_attempts,
            max_draft_attempts=max_draft_attempts,
            patch_attempts=patch_attempts,
            max_patch_attempts=max_patch_attempts,
            critique_accepted=critique_accepted,
            critique_issues_count=critique_issues_count,
            compiler_success=compiler_event.success if compiler_event is not None else None,
        )

        events.append(
            AgentStateEvent(
                session_id=session_id,
                thread_id=thread_id,
                node=node_name,
                conspect_status=conspect_status,
                draft_attempts=draft_attempts,
                max_draft_attempts=max_draft_attempts,
                patch_attempts=patch_attempts,
                max_patch_attempts=max_patch_attempts,
                critique_accepted=critique_accepted,
                critique_summary=critique_summary,
                critique_issues_count=critique_issues_count,
                step_progress=step_progress,
                progress_detail=progress_detail,
                error_message=raw_error if isinstance(raw_error, str) else None,
                execution_trace=execution_trace,
                timestamp=now,
            )
        )

        draft_tex = state_update.get("draft_tex")
        if isinstance(draft_tex, str):
            events.append(
                DraftLatexSnapshotEvent.from_tex(
                    session_id=session_id,
                    node=node_name,
                    draft_tex=draft_tex,
                    draft_attempts=draft_attempts,
                    patch_attempts=patch_attempts,
                    timestamp=now,
                )
            )

        if compiler_event is not None:
            events.append(compiler_event)

        return events

    async def publish(self, session_id: str, *events: StreamEvent) -> None:
        """Publish one or more stream events to all active subscribers for ``session_id``."""
        if not events:
            return

        async with self._lock:
            if self._history_limit > 0:
                history = self._history.get(session_id)
                if history is None:
                    history = deque(maxlen=self._history_limit)
                    self._history[session_id] = history
                history.extend(events)

            queues = tuple(self._subscribers.get(session_id, ()))

        for queue in queues:
            for event in events:
                _enqueue_with_drop_oldest(queue, event, session_id=session_id)

    @contextlib.asynccontextmanager
    async def subscribe(
        self,
        session_id: str,
        *,
        replay: bool = True,
    ) -> AsyncIterator[tuple[list[StreamEvent], asyncio.Queue[StreamEvent]]]:
        """Atomically snapshot replay history and register a live event queue."""
        queue: asyncio.Queue[StreamEvent] = asyncio.Queue(maxsize=self._max_queue_size)

        async with self._lock:
            buffered = list(self._history.get(session_id, ())) if replay else []
            subscribers = self._subscribers.setdefault(session_id, set())
            subscribers.add(queue)

        try:
            yield buffered, queue
        finally:
            async with self._lock:
                subscribers = self._subscribers.get(session_id)
                if subscribers is not None:
                    subscribers.discard(queue)
                    if not subscribers:
                        del self._subscribers[session_id]


def _enqueue_with_drop_oldest(
    queue: asyncio.Queue[StreamEvent],
    event: StreamEvent,
    *,
    session_id: str,
) -> None:
    """Insert an event into a bounded subscriber queue, evicting the oldest if full."""
    try:
        queue.put_nowait(event)
    except asyncio.QueueFull:
        with contextlib.suppress(asyncio.QueueEmpty):
            queue.get_nowait()
        with contextlib.suppress(asyncio.QueueFull):
            queue.put_nowait(event)
        logger.warning(
            "Subscriber queue overflow for session '%s'; dropped oldest buffered event.",
            session_id,
        )


def _coerce_conspect_status(raw: object) -> ConspectStatus | None:
    if isinstance(raw, ConspectStatus):
        return raw
    if isinstance(raw, str):
        with contextlib.suppress(ValueError):
            return ConspectStatus(raw)
    return None


def _coerce_optional_int(raw: object) -> int | None:
    if isinstance(raw, int) and not isinstance(raw, bool):
        return raw
    return None


def _compute_node_step_progress(
    *,
    node_name: str,
    draft_attempts: int | None,
    max_draft_attempts: int | None,
    patch_attempts: int | None,
    max_patch_attempts: int | None,
    critique_accepted: bool | None,
    critique_issues_count: int | None,
    compiler_success: bool | None,
) -> tuple[int, str | None]:
    """Compute step completion percentage and label detail for a finished LangGraph node."""
    normalized = node_name.lower()
    if normalized == "drafting":
        if draft_attempts is not None and max_draft_attempts:
            return 100, f"Draft {draft_attempts}/{max_draft_attempts}"
        return 100, None

    if normalized in ("critic", "critiquing"):
        if critique_accepted is True:
            return 100, "Approved"
        if critique_accepted is False:
            issues = critique_issues_count or 0
            return 100, f"Revision ({issues} issue{'s' if issues != 1 else ''})"
        return 100, None

    if normalized in ("compiler", "compiling"):
        if compiler_success is True:
            return 100, "Clean compile"
        if compiler_success is False:
            return 100, "Compile errors"
        return 100, None

    if normalized == "patching":
        attempts = patch_attempts or 1
        budget = max_patch_attempts or 3
        pct = min(95, max(20, round((attempts / max(1, budget)) * 90)))
        return pct, f"Patch {attempts}/{budget}"

    return 100, None


def _extract_critique_fields(
    raw: object,
) -> tuple[bool | None, str | None, int | None]:
    if isinstance(raw, CritiqueReport):
        return raw.accepted, raw.summary, len(raw.issues)
    if isinstance(raw, Mapping):
        accepted = raw.get("accepted")
        summary = raw.get("summary")
        issues = raw.get("issues")
        return (
            accepted if isinstance(accepted, bool) else None,
            summary if isinstance(summary, str) else None,
            len(issues) if isinstance(issues, list) else None,
        )
    return None, None, None


def _extract_compiler_event(
    *,
    session_id: str,
    node_name: str,
    state_update: Mapping[str, Any],
    timestamp: datetime,
) -> CompilerLogEvent | None:
    comp_result = state_update.get("compilation_result")
    if isinstance(comp_result, CompilationResult):
        return CompilerLogEvent(
            session_id=session_id,
            node=node_name,
            success=comp_result.success,
            log=comp_result.log,
            errors=list(comp_result.errors),
            output_filename=comp_result.output_filename,
            timestamp=timestamp,
        )
    if isinstance(comp_result, Mapping):
        raw_errors = comp_result.get("errors")
        errors = [
            err if isinstance(err, LatexError) else LatexError.model_validate(err)
            for err in (raw_errors if isinstance(raw_errors, list) else [])
        ]
        return CompilerLogEvent(
            session_id=session_id,
            node=node_name,
            success=bool(comp_result.get("success", False)),
            log=str(comp_result.get("log", "")),
            errors=errors,
            output_filename=str(comp_result.get("output_filename", "document.pdf")),
            timestamp=timestamp,
        )

    raw_compiler_errors = state_update.get("compiler_errors")
    if isinstance(raw_compiler_errors, list) and raw_compiler_errors:
        errors = [
            err if isinstance(err, LatexError) else LatexError.model_validate(err)
            for err in raw_compiler_errors
        ]
        return CompilerLogEvent(
            session_id=session_id,
            node=node_name,
            success=False,
            log="",
            errors=errors,
            timestamp=timestamp,
        )
    return None
