"""Transport-agnostic pipeline event observer protocol for streaming updates."""

from collections.abc import Mapping
from typing import Any, Protocol, runtime_checkable

from nestor.pipeline.session import SessionStateEvent, TaskSession


@runtime_checkable
class PipelineEventObserver(Protocol):
    """Observer protocol receiving pipeline lifecycle and LangGraph node updates."""

    async def on_session_transition(
        self,
        session: TaskSession,
        event: SessionStateEvent,
    ) -> None:
        """Handle a session lifecycle state transition."""
        ...

    async def on_graph_node_update(
        self,
        session_id: str,
        thread_id: str,
        node_name: str,
        state_update: Mapping[str, Any],
    ) -> None:
        """Handle a single LangGraph node update emitted during streaming execution."""
        ...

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
        """Handle granular intra-stage progress updates (e.g. preprocessing batches)."""
        ...
