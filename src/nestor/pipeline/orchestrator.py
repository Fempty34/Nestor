"""Async orchestration service coordinating preprocessing, agent loops, and HITL sessions."""

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator, Mapping
from pathlib import Path
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, ConfigDict, Field

from nestor.domain.contracts.dtc import CourseMetadata, LectureDTC
from nestor.pipeline.conspect.graph import (
    DEFAULT_MAX_DRAFT_ATTEMPTS,
    DEFAULT_MAX_PATCH_ATTEMPTS,
    build_conspect_graph,
    compile_tex_node,
)
from nestor.pipeline.conspect.nodes.drafting import LOW_CONFIDENCE_THRESHOLD
from nestor.pipeline.conspect.state import (
    ConspectState,
    ConspectStatus,
    CritiqueReport,
    create_initial_conspect_state,
)
from nestor.pipeline.events import PipelineEventObserver
from nestor.pipeline.preprocessing import LecturePreprocessor
from nestor.pipeline.session import (
    _UNSET,
    InvalidStateTransitionError,
    SessionAlreadyRunningError,
    SessionManager,
    SessionStatus,
    TaskSession,
)
from nestor.ports.compiler import LatexError, TexCompiler
from nestor.ports.llm import LlmClient

logger = logging.getLogger(__name__)

_ADDITIVE_STATE_KEYS: frozenset[str] = frozenset({"execution_trace", "critique_history"})


class HitlPolicy(BaseModel):
    """Policy governing automatic Human-in-the-Loop (HITL) pause checkpoints."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    pause_after_preprocessing: bool = Field(
        default=False,
        description="Pause in HITL_PAUSE after preprocessing before starting the agent loop.",
    )
    pause_on_low_confidence: bool = Field(
        default=False,
        description="Pause in HITL_PAUSE when any DTC block confidence falls below threshold.",
    )
    confidence_threshold: float = Field(
        default=LOW_CONFIDENCE_THRESHOLD,
        ge=0.0,
        le=1.0,
        description="Minimum DTC block confidence score before flagging for human review.",
    )
    pause_on_unresolved_critique: bool = Field(
        default=False,
        description="Pause in HITL_PAUSE if drafting budget exhausted without Critic approval.",
    )
    pause_before_completion: bool = Field(
        default=False,
        description="Always pause in HITL_PAUSE after compilation for final human sign-off.",
    )

    def evaluate_post_agent_loop(
        self,
        lecture: LectureDTC,
        critique: CritiqueReport | None,
    ) -> str | None:
        """Return a human-readable HITL pause reason if any post-graph trigger matches."""
        if self.pause_before_completion:
            return "Final human review requested before completion."
        if self.pause_on_unresolved_critique and critique is not None and not critique.accepted:
            return "Drafting budget exhausted without Critic approval; human review required."
        if self.pause_on_low_confidence and any(
            block.metadata.confidence < self.confidence_threshold for block in lecture.blocks
        ):
            return (
                "Lecture contains low-confidence DTC blocks below "
                f"{self.confidence_threshold:.2f} requiring human verification."
            )
        return None


class PipelineOrchestrator:
    """Async orchestration service managing full pipeline dispatch and session lifecycles."""

    def __init__(
        self,
        *,
        session_manager: SessionManager | None = None,
        preprocessor: LecturePreprocessor | None = None,
        conspect_graph: CompiledStateGraph[ConspectState, Any, ConspectState, ConspectState]
        | None = None,
        llm_client: LlmClient | None = None,
        critic_llm_client: LlmClient | None = None,
        patcher_llm_client: LlmClient | None = None,
        tex_compiler: TexCompiler | None = None,
        checkpointer: BaseCheckpointSaver[Any] | None = None,
        default_hitl_policy: HitlPolicy | None = None,
        max_concurrent_tasks: int | None = None,
        event_observer: PipelineEventObserver | None = None,
    ) -> None:
        if conspect_graph is not None and any(
            arg is not None
            for arg in (llm_client, critic_llm_client, patcher_llm_client, checkpointer)
        ):
            msg = (
                "Pass either 'conspect_graph' or LLM/checkpointer construction arguments, not both."
            )
            raise ValueError(msg)

        if max_concurrent_tasks is not None and max_concurrent_tasks < 1:
            msg = f"max_concurrent_tasks must be >= 1, got {max_concurrent_tasks}."
            raise ValueError(msg)

        self.session_manager = session_manager or SessionManager()
        self._preprocessor = preprocessor or LecturePreprocessor()
        self._tex_compiler = tex_compiler
        self._default_hitl_policy = default_hitl_policy or HitlPolicy()
        self._semaphore = (
            asyncio.Semaphore(max_concurrent_tasks) if max_concurrent_tasks is not None else None
        )
        self._conspect_graph = conspect_graph or build_conspect_graph(
            llm_client=llm_client,
            critic_llm_client=critic_llm_client,
            patcher_llm_client=patcher_llm_client,
            tex_compiler=tex_compiler,
            checkpointer=checkpointer,
            use_memory_checkpointer=checkpointer is None,
        )
        self._tasks: dict[str, asyncio.Task[TaskSession]] = {}
        self._observers: list[PipelineEventObserver] = []
        if event_observer is not None:
            self._observers.append(event_observer)

    def add_observer(self, observer: PipelineEventObserver) -> None:
        """Register an event observer if not already attached."""
        if observer not in self._observers:
            self._observers.append(observer)

    def remove_observer(self, observer: PipelineEventObserver) -> None:
        """Detach a previously registered event observer."""
        with contextlib.suppress(ValueError):
            self._observers.remove(observer)

    @property
    def active_task_count(self) -> int:
        """Return count of currently running background orchestration tasks."""
        return sum(1 for task in self._tasks.values() if not task.done())

    async def dispatch(
        self,
        video_path: Path | str,
        *,
        course_metadata: CourseMetadata | None = None,
        session_id: str | None = None,
        thread_id: str | None = None,
        hitl_policy: HitlPolicy | None = None,
        max_draft_attempts: int = DEFAULT_MAX_DRAFT_ATTEMPTS,
        max_patch_attempts: int = DEFAULT_MAX_PATCH_ATTEMPTS,
    ) -> TaskSession:
        """Create a PENDING session and asynchronously dispatch full pipeline execution.

        Returns immediately with the created ``TaskSession`` while preprocessing and
        conspect generation execute in a tracked background ``asyncio.Task``.
        """
        self._validate_budgets(max_draft_attempts, max_patch_attempts)
        resolved_video_path = Path(video_path)
        resolved_policy = hitl_policy or self._default_hitl_policy

        session = await self.session_manager.create_session(
            session_id=session_id,
            thread_id=thread_id,
            video_path=resolved_video_path,
            course_metadata=course_metadata,
        )
        await self._notify_session_transition(session)

        self._spawn_task(
            session.session_id,
            self._execute_full_pipeline(
                session_id=session.session_id,
                thread_id=session.thread_id,
                video_path=resolved_video_path,
                course_metadata=course_metadata,
                policy=resolved_policy,
                max_draft_attempts=max_draft_attempts,
                max_patch_attempts=max_patch_attempts,
            ),
        )
        return session

    async def dispatch_from_lecture(
        self,
        lecture: LectureDTC,
        *,
        session_id: str | None = None,
        thread_id: str | None = None,
        hitl_policy: HitlPolicy | None = None,
        max_draft_attempts: int = DEFAULT_MAX_DRAFT_ATTEMPTS,
        max_patch_attempts: int = DEFAULT_MAX_PATCH_ATTEMPTS,
    ) -> TaskSession:
        """Create a PENDING session from a pre-built ``LectureDTC`` and dispatch the agent loop."""
        self._validate_budgets(max_draft_attempts, max_patch_attempts)
        resolved_policy = hitl_policy or self._default_hitl_policy

        session = await self.session_manager.create_session(
            session_id=session_id,
            thread_id=thread_id,
            course_metadata=lecture.course_metadata,
            lecture=lecture,
        )
        await self._notify_session_transition(session)

        self._spawn_task(
            session.session_id,
            self._execute_conspect_only(
                session_id=session.session_id,
                thread_id=session.thread_id,
                lecture=lecture,
                policy=resolved_policy,
                max_draft_attempts=max_draft_attempts,
                max_patch_attempts=max_patch_attempts,
            ),
        )
        return session

    async def execute(
        self,
        video_path: Path | str,
        *,
        course_metadata: CourseMetadata | None = None,
        session_id: str | None = None,
        thread_id: str | None = None,
        hitl_policy: HitlPolicy | None = None,
        max_draft_attempts: int = DEFAULT_MAX_DRAFT_ATTEMPTS,
        max_patch_attempts: int = DEFAULT_MAX_PATCH_ATTEMPTS,
        timeout: float | None = None,
    ) -> TaskSession:
        """Dispatch full pipeline execution and await the resulting session snapshot."""
        session = await self.dispatch(
            video_path,
            course_metadata=course_metadata,
            session_id=session_id,
            thread_id=thread_id,
            hitl_policy=hitl_policy,
            max_draft_attempts=max_draft_attempts,
            max_patch_attempts=max_patch_attempts,
        )
        return await self.wait_for_session(session.session_id, timeout=timeout)

    async def get_session(self, session_id: str) -> TaskSession:
        """Retrieve the latest immutable snapshot for ``session_id``."""
        return await self.session_manager.get_session(session_id)

    async def list_sessions(
        self,
        *,
        status: SessionStatus | None = None,
    ) -> list[TaskSession]:
        """List managed task sessions, optionally filtered by lifecycle status."""
        return await self.session_manager.list_sessions(status=status)

    async def wait_for_session(
        self,
        session_id: str,
        *,
        timeout: float | None = None,
    ) -> TaskSession:
        """Await completion of an active background task for ``session_id`` if one exists.

        Uses ``asyncio.shield`` so caller-side timeouts do not cancel the background job.
        """
        task = self._tasks.get(session_id)
        if task is not None and not task.done():
            await asyncio.wait_for(asyncio.shield(task), timeout=timeout)
        return await self.session_manager.get_session(session_id)

    async def pause_session(
        self,
        session_id: str,
        *,
        reason: str = "Paused for Human-in-the-Loop review",
    ) -> TaskSession:
        """Transition an active PREPROCESSING or AGENT_LOOP session into HITL_PAUSE."""
        return await self._transition(
            session_id,
            SessionStatus.HITL_PAUSE,
            reason=reason,
            hitl_reason=reason,
        )

    async def resume_session(
        self,
        session_id: str,
        *,
        approved: bool = True,
        edited_tex: str | None = None,
        recompile: bool = False,
        reason: str | None = None,
        max_draft_attempts: int = DEFAULT_MAX_DRAFT_ATTEMPTS,
        max_patch_attempts: int = DEFAULT_MAX_PATCH_ATTEMPTS,
    ) -> TaskSession:
        """Resume a session paused in ``SessionStatus.HITL_PAUSE``.

        Supports rejecting the draft (-> ``FAILED``), approving an existing compiled PDF
        (-> ``COMPLETED``), resuming a post-preprocessing pause or interrupted LangGraph
        thread (-> ``AGENT_LOOP``), and recompiling human-edited LaTeX source.
        """
        self._validate_budgets(max_draft_attempts, max_patch_attempts)
        self._ensure_not_running(session_id)

        session = await self.session_manager.get_session(session_id)
        if session.status != SessionStatus.HITL_PAUSE:
            target = SessionStatus.COMPLETED if approved else SessionStatus.FAILED
            raise InvalidStateTransitionError(session_id, session.status, target)

        if not approved:
            rejection_reason = reason or "Rejected during Human-in-the-Loop review."
            return await self._transition(
                session_id,
                SessionStatus.FAILED,
                reason=rejection_reason,
                error_message=rejection_reason,
            )

        config = self._build_graph_config(session.thread_id)
        pending_nodes = await self._get_pending_graph_nodes(config)

        # Case 1: Paused right after preprocessing before entering the conspect graph.
        if session.conspect_status is None and session.draft_tex is None and not pending_nodes:
            if session.lecture is None:
                msg = f"Session '{session_id}' has no LectureDTC payload to resume."
                return await self._transition(
                    session_id,
                    SessionStatus.FAILED,
                    reason="Missing LectureDTC payload on HITL resume",
                    error_message=msg,
                )

            await self._transition(
                session_id,
                SessionStatus.AGENT_LOOP,
                reason=reason or "Resuming conspect agent loop after preprocessing review",
            )
            return await self._run_conspect_stage(
                session_id=session_id,
                thread_id=session.thread_id,
                lecture=session.lecture,
                policy=HitlPolicy(),
                graph_input=create_initial_conspect_state(
                    session.lecture,
                    max_draft_attempts=max_draft_attempts,
                    max_patch_attempts=max_patch_attempts,
                ),
            )

        # Case 2: LangGraph paused mid-execution on a checkpointer interrupt.
        if pending_nodes:
            if session.lecture is None:
                msg = f"Session '{session_id}' has no LectureDTC payload to resume."
                return await self._transition(
                    session_id,
                    SessionStatus.FAILED,
                    reason="Missing LectureDTC payload on interrupted graph resume",
                    error_message=msg,
                )

            await self._transition(
                session_id,
                SessionStatus.AGENT_LOOP,
                reason=reason or "Resuming interrupted conspect graph",
                draft_tex=edited_tex if edited_tex is not None else session.draft_tex,
            )
            if edited_tex is not None:
                await self._conspect_graph.aupdate_state(config, {"draft_tex": edited_tex})

            return await self._run_conspect_stage(
                session_id=session_id,
                thread_id=session.thread_id,
                lecture=session.lecture,
                policy=HitlPolicy(),
                graph_input=None,
            )

        # Case 3: Post-loop HITL edit or explicit recompilation requested.
        if edited_tex is not None or recompile:
            tex_to_compile = edited_tex if edited_tex is not None else (session.draft_tex or "")
            await self._transition(
                session_id,
                SessionStatus.AGENT_LOOP,
                reason=reason or "Recompiling LaTeX after Human-in-the-Loop review",
                draft_tex=tex_to_compile,
            )
            return await self._compile_edited_tex(
                session_id=session_id,
                thread_id=session.thread_id,
                lecture=session.lecture,
                draft_tex=tex_to_compile,
                existing_trace=session.execution_trace,
            )

        # Case 4: Approved existing compiled output as-is.
        if session.pdf_bytes is not None:
            return await self._transition(
                session_id,
                SessionStatus.COMPLETED,
                reason=reason or "Approved during Human-in-the-Loop review",
            )

        return await self._transition(
            session_id,
            SessionStatus.FAILED,
            reason="No compiled PDF available upon HITL approval",
            error_message="Cannot complete session without a compiled PDF artifact.",
        )

    async def cancel_session(
        self,
        session_id: str,
        *,
        reason: str = "Session cancelled by caller.",
    ) -> TaskSession:
        """Cancel an active or pending/paused session and transition it to FAILED."""
        session = await self.session_manager.get_session(session_id)
        if session.is_terminal:
            raise InvalidStateTransitionError(session_id, session.status, SessionStatus.FAILED)

        task = self._tasks.get(session_id)
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
            updated = await self.session_manager.get_session(session_id)
            if updated.is_terminal:
                return updated

        return await self._mark_failed_if_active(
            session_id,
            reason=reason,
            error_message=reason,
        )

    async def shutdown(
        self,
        *,
        cancel_active: bool = True,
        timeout: float | None = 5.0,
    ) -> None:
        """Drain or cancel all background tasks tracked by this orchestrator."""
        active_tasks = [task for task in self._tasks.values() if not task.done()]
        if not active_tasks:
            return

        if cancel_active:
            for task in active_tasks:
                task.cancel()

        done, pending = await asyncio.wait(active_tasks, timeout=timeout)
        for task in done:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task

        for task in pending:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task

    @contextlib.asynccontextmanager
    async def _acquire_slot(self) -> AsyncIterator[None]:
        if self._semaphore is None:
            yield
            return
        async with self._semaphore:
            yield

    def _spawn_task(self, session_id: str, coro: Any) -> asyncio.Task[TaskSession]:
        self._ensure_not_running(session_id)
        task = asyncio.create_task(coro, name=f"nestor-session-{session_id}")
        self._tasks[session_id] = task

        def _cleanup(completed_task: asyncio.Task[TaskSession]) -> None:
            if self._tasks.get(session_id) is completed_task:
                self._tasks.pop(session_id, None)

        task.add_done_callback(_cleanup)
        return task

    def _ensure_not_running(self, session_id: str) -> None:
        existing_task = self._tasks.get(session_id)
        if existing_task is not None and not existing_task.done():
            raise SessionAlreadyRunningError(session_id)

    async def _execute_full_pipeline(
        self,
        *,
        session_id: str,
        thread_id: str,
        video_path: Path,
        course_metadata: CourseMetadata | None,
        policy: HitlPolicy,
        max_draft_attempts: int,
        max_patch_attempts: int,
    ) -> TaskSession:
        try:
            async with self._acquire_slot():
                await self._transition(
                    session_id,
                    SessionStatus.PREPROCESSING,
                    reason="Starting lecture preprocessing",
                )
                prep_result = await self._preprocessor.process(
                    video_path,
                    course_metadata=course_metadata,
                )

                if policy.pause_after_preprocessing:
                    return await self._transition(
                        session_id,
                        SessionStatus.HITL_PAUSE,
                        reason="Manual review requested after preprocessing",
                        lecture=prep_result.lecture,
                        preprocessing_telemetry=prep_result.telemetry,
                        hitl_reason="Manual review requested after preprocessing.",
                    )

                await self._transition(
                    session_id,
                    SessionStatus.AGENT_LOOP,
                    reason="Preprocessing complete; starting conspect agent loop",
                    lecture=prep_result.lecture,
                    preprocessing_telemetry=prep_result.telemetry,
                )
                return await self._run_conspect_stage(
                    session_id=session_id,
                    thread_id=thread_id,
                    lecture=prep_result.lecture,
                    policy=policy,
                    graph_input=create_initial_conspect_state(
                        prep_result.lecture,
                        max_draft_attempts=max_draft_attempts,
                        max_patch_attempts=max_patch_attempts,
                    ),
                )
        except asyncio.CancelledError:
            await self._mark_failed_if_active(
                session_id,
                reason="Pipeline execution cancelled",
                error_message="Pipeline execution was cancelled.",
            )
            raise
        except Exception as exc:
            logger.exception("Pipeline execution failed for session '%s'", session_id)
            return await self._mark_failed_if_active(
                session_id,
                reason="Pipeline execution failed",
                error_message=f"{type(exc).__name__}: {exc}",
            )

    async def _execute_conspect_only(
        self,
        *,
        session_id: str,
        thread_id: str,
        lecture: LectureDTC,
        policy: HitlPolicy,
        max_draft_attempts: int,
        max_patch_attempts: int,
    ) -> TaskSession:
        try:
            async with self._acquire_slot():
                await self._transition(
                    session_id,
                    SessionStatus.AGENT_LOOP,
                    reason="Starting conspect agent loop from provided LectureDTC",
                    lecture=lecture,
                )
                return await self._run_conspect_stage(
                    session_id=session_id,
                    thread_id=thread_id,
                    lecture=lecture,
                    policy=policy,
                    graph_input=create_initial_conspect_state(
                        lecture,
                        max_draft_attempts=max_draft_attempts,
                        max_patch_attempts=max_patch_attempts,
                    ),
                )
        except asyncio.CancelledError:
            await self._mark_failed_if_active(
                session_id,
                reason="Pipeline execution cancelled",
                error_message="Pipeline execution was cancelled.",
            )
            raise
        except Exception as exc:
            logger.exception("Conspect execution failed for session '%s'", session_id)
            return await self._mark_failed_if_active(
                session_id,
                reason="Conspect execution failed",
                error_message=f"{type(exc).__name__}: {exc}",
            )

    async def _run_conspect_stage(
        self,
        *,
        session_id: str,
        thread_id: str,
        lecture: LectureDTC,
        policy: HitlPolicy,
        graph_input: ConspectState | None,
    ) -> TaskSession:
        config = self._build_graph_config(thread_id)
        final_state = await self._execute_graph_streaming(
            session_id=session_id,
            thread_id=thread_id,
            graph_input=graph_input,
            config=config,
        )
        pending_nodes = await self._get_pending_graph_nodes(config)
        artifacts = self._extract_graph_artifacts(final_state)

        if pending_nodes:
            pause_reason = f"Conspect graph paused before node(s): {', '.join(pending_nodes)}."
            return await self._transition(
                session_id,
                SessionStatus.HITL_PAUSE,
                reason=pause_reason,
                hitl_reason=pause_reason,
                **artifacts,
            )

        conspect_status = artifacts["conspect_status"]
        pdf_bytes = artifacts["pdf_bytes"]
        if conspect_status == ConspectStatus.FAILED or pdf_bytes is None:
            err_msg = (
                artifacts["error_message"]
                or "Conspect generation failed without producing a PDF artifact."
            )
            artifacts["error_message"] = err_msg
            return await self._transition(
                session_id,
                SessionStatus.FAILED,
                reason="Conspect generation failed",
                **artifacts,
            )

        hitl_reason = policy.evaluate_post_agent_loop(lecture, artifacts["critique"])
        if hitl_reason is not None:
            return await self._transition(
                session_id,
                SessionStatus.HITL_PAUSE,
                reason=hitl_reason,
                hitl_reason=hitl_reason,
                **artifacts,
            )

        return await self._transition(
            session_id,
            SessionStatus.COMPLETED,
            reason="Pipeline completed successfully",
            **artifacts,
        )

    async def _compile_edited_tex(
        self,
        *,
        session_id: str,
        thread_id: str,
        lecture: LectureDTC | None,
        draft_tex: str,
        existing_trace: list[str],
    ) -> TaskSession:
        try:
            compile_state: ConspectState = {
                "lecture": lecture,  # type: ignore[typeddict-item]
                "draft_tex": draft_tex,
                "patch_attempts": 0,
                "max_patch_attempts": 0,
            }
            compile_update = await compile_tex_node(
                compile_state,
                tex_compiler=self._tex_compiler,
            )
        except Exception as exc:
            logger.exception("HITL recompilation raised an error for session '%s'", session_id)
            return await self._transition(
                session_id,
                SessionStatus.FAILED,
                reason="HITL LaTeX recompilation failed",
                draft_tex=draft_tex,
                pdf_bytes=None,
                conspect_status=ConspectStatus.FAILED,
                error_message=f"{type(exc).__name__}: {exc}",
            )

        await self._notify_graph_node_update(
            session_id=session_id,
            thread_id=thread_id,
            node_name="hitl_compile",
            state_update={"draft_tex": draft_tex, **compile_update},
        )

        updated_trace = [*existing_trace, "hitl_compile"]
        if compile_update["status"] == ConspectStatus.COMPLETED:
            return await self._transition(
                session_id,
                SessionStatus.COMPLETED,
                reason="Human-edited LaTeX compiled successfully",
                draft_tex=draft_tex,
                pdf_bytes=compile_update["pdf_bytes"],
                compiler_errors=[],
                conspect_status=ConspectStatus.COMPLETED,
                execution_trace=updated_trace,
            )

        return await self._transition(
            session_id,
            SessionStatus.FAILED,
            reason="Human-edited LaTeX failed compilation",
            draft_tex=draft_tex,
            pdf_bytes=None,
            compiler_errors=compile_update["compiler_errors"],
            conspect_status=ConspectStatus.FAILED,
            execution_trace=updated_trace,
            error_message=compile_update["error_message"]
            or "Human-edited LaTeX compilation failed.",
        )

    async def _mark_failed_if_active(
        self,
        session_id: str,
        *,
        reason: str,
        error_message: str,
    ) -> TaskSession:
        session = await self.session_manager.get_session(session_id)
        if session.is_terminal:
            return session
        return await self._transition(
            session_id,
            SessionStatus.FAILED,
            reason=reason,
            error_message=error_message,
        )

    async def _transition(
        self,
        session_id: str,
        to_status: SessionStatus,
        *,
        reason: str | None = None,
        lecture: LectureDTC | None = _UNSET,
        preprocessing_telemetry: Any = _UNSET,
        conspect_status: ConspectStatus | None = _UNSET,
        draft_tex: str | None = _UNSET,
        pdf_bytes: bytes | None = _UNSET,
        critique: CritiqueReport | None = _UNSET,
        compiler_errors: list[LatexError] | None = _UNSET,
        execution_trace: list[str] | None = _UNSET,
        hitl_reason: str | None = _UNSET,
        error_message: str | None = _UNSET,
    ) -> TaskSession:
        updated = await self.session_manager.transition(
            session_id,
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
            hitl_reason=hitl_reason,
            error_message=error_message,
        )
        await self._notify_session_transition(updated)
        return updated

    async def _execute_graph_streaming(
        self,
        *,
        session_id: str,
        thread_id: str,
        graph_input: ConspectState | None,
        config: dict[str, Any],
    ) -> Mapping[str, Any]:
        if not hasattr(self._conspect_graph, "astream"):
            return await self._conspect_graph.ainvoke(graph_input, config=config)

        accumulated_state: dict[str, Any] = dict(graph_input) if graph_input is not None else {}
        async for chunk in self._conspect_graph.astream(
            graph_input,
            config=config,
            stream_mode="updates",
        ):
            if not isinstance(chunk, Mapping):
                continue
            for node_name, node_update in chunk.items():
                if node_name.startswith("__") or not isinstance(node_update, Mapping):
                    continue
                self._merge_state_update(accumulated_state, node_update)
                await self._notify_graph_node_update(
                    session_id=session_id,
                    thread_id=thread_id,
                    node_name=node_name,
                    state_update=node_update,
                )

        if getattr(self._conspect_graph, "checkpointer", None) is not None:
            try:
                snapshot = await self._conspect_graph.aget_state(config)  # type: ignore[arg-type]
            except Exception:
                snapshot = None
            if snapshot is not None and isinstance(snapshot.values, Mapping):
                return dict(snapshot.values)

        return accumulated_state

    async def _notify_session_transition(self, session: TaskSession) -> None:
        if not self._observers or not session.state_history:
            return
        event = session.state_history[-1]
        for observer in tuple(self._observers):
            try:
                await observer.on_session_transition(session, event)
            except Exception:
                logger.warning(
                    "Pipeline observer '%s' failed during on_session_transition for session '%s'",
                    type(observer).__name__,
                    session.session_id,
                    exc_info=True,
                )

    async def _notify_graph_node_update(
        self,
        *,
        session_id: str,
        thread_id: str,
        node_name: str,
        state_update: Mapping[str, Any],
    ) -> None:
        if not self._observers:
            return
        for observer in tuple(self._observers):
            try:
                await observer.on_graph_node_update(session_id, thread_id, node_name, state_update)
            except Exception:
                logger.warning(
                    "Pipeline observer '%s' failed during on_graph_node_update (%s) for session '%s'",
                    type(observer).__name__,
                    node_name,
                    session_id,
                    exc_info=True,
                )

    @staticmethod
    def _merge_state_update(target: dict[str, Any], update: Mapping[str, Any]) -> None:
        for key, value in update.items():
            if key in _ADDITIVE_STATE_KEYS and isinstance(value, list):
                existing = target.get(key)
                if isinstance(existing, list):
                    target[key] = [*existing, *value]
                else:
                    target[key] = list(value)
            else:
                target[key] = value

    async def _get_pending_graph_nodes(self, config: dict[str, Any]) -> tuple[str, ...]:
        if getattr(self._conspect_graph, "checkpointer", None) is None:
            return ()
        try:
            snapshot = await self._conspect_graph.aget_state(config)  # type: ignore[arg-type]
        except Exception:
            return ()
        if snapshot is None or not snapshot.next:
            return ()
        return tuple(snapshot.next)

    @staticmethod
    def _build_graph_config(thread_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": thread_id}}

    @staticmethod
    def _validate_budgets(max_draft_attempts: int, max_patch_attempts: int) -> None:
        if max_draft_attempts < 1:
            msg = f"max_draft_attempts must be >= 1, got {max_draft_attempts}"
            raise ValueError(msg)
        if max_patch_attempts < 0:
            msg = f"max_patch_attempts must be >= 0, got {max_patch_attempts}"
            raise ValueError(msg)

    @staticmethod
    def _extract_graph_artifacts(final_state: Mapping[str, Any]) -> dict[str, Any]:
        compiler_errors: list[LatexError] = list(final_state.get("compiler_errors") or [])
        execution_trace: list[str] = list(final_state.get("execution_trace") or [])
        return {
            "conspect_status": final_state.get("status"),
            "draft_tex": final_state.get("draft_tex"),
            "pdf_bytes": final_state.get("pdf_bytes"),
            "critique": final_state.get("critique"),
            "compiler_errors": compiler_errors,
            "execution_trace": execution_trace,
            "error_message": final_state.get("error_message"),
        }
