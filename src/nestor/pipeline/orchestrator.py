"""Async orchestration service coordinating preprocessing, agent loops, and HITL sessions."""

import asyncio
import contextlib
import inspect
import logging
from collections.abc import AsyncIterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, ConfigDict, Field, model_validator

from nestor.adapters.outbound.telemetry.langfuse import (
    build_langgraph_callbacks,
    build_langgraph_trace_metadata,
    build_lecture_trace_attributes,
    langfuse_trace_scope,
)
from nestor.core.config.runtime import RuntimeConfig, RuntimeConfigProvider
from nestor.domain.contracts.dtc import CourseMetadata, LectureDTC
from nestor.pipeline.conspect.graph import (
    DEFAULT_MAX_DRAFT_ATTEMPTS,
    DEFAULT_MAX_PATCH_ATTEMPTS,
    NODE_COMPILER,
    NODE_CRITIC,
    NODE_DRAFTING,
    InterruptTarget,
    build_conspect_graph,
    compile_tex_node,
    normalize_interrupt_points,
)
from nestor.pipeline.conspect.nodes.drafting import LOW_CONFIDENCE_THRESHOLD
from nestor.pipeline.conspect.state import (
    INJECTABLE_STATE_KEYS,
    AmbiguousMathSection,
    ConspectState,
    ConspectStatus,
    CritiqueReport,
    DTCBlockOverride,
    HumanOverrideRecord,
    apply_block_overrides,
    create_initial_conspect_state,
    extract_ambiguous_math_sections,
)
from nestor.pipeline.events import PipelineEventObserver
from nestor.pipeline.preprocessing import LecturePreprocessor
from nestor.pipeline.session import (
    _UNSET,
    InvalidStateTransitionError,
    SessionAlreadyRunningError,
    SessionManager,
    SessionStatus,
    SessionStore,
    TaskSession,
)
from nestor.ports.compiler import LatexError, TexCompiler
from nestor.ports.llm import LlmClient

logger = logging.getLogger(__name__)

_ADDITIVE_STATE_KEYS: frozenset[str] = frozenset(
    {"execution_trace", "critique_history", "human_overrides"}
)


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
    pause_before_compile_on_ambiguous_math: bool = Field(
        default=False,
        description=(
            "Attach a runtime interrupt_before=['compiler'] checkpoint when ambiguous "
            "or low-confidence math sections are detected."
        ),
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
    interrupt_before: tuple[str, ...] = Field(
        default=(),
        description="Optional per-session LangGraph interrupt_before node names.",
    )
    interrupt_after: tuple[str, ...] = Field(
        default=(),
        description="Optional per-session LangGraph interrupt_after node names.",
    )

    @model_validator(mode="after")
    def validate_interrupt_nodes(self) -> "HitlPolicy":
        """Validate and deduplicate configured LangGraph interrupt node names."""
        normalized_before = normalize_interrupt_points(
            self.interrupt_before or None,
            param_name="interrupt_before",
        )
        normalized_after = normalize_interrupt_points(
            self.interrupt_after or None,
            param_name="interrupt_after",
        )
        object.__setattr__(
            self,
            "interrupt_before",
            tuple(normalized_before) if isinstance(normalized_before, list) else (),
        )
        object.__setattr__(
            self,
            "interrupt_after",
            tuple(normalized_after) if isinstance(normalized_after, list) else (),
        )
        return self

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


class CheckpointInspection(BaseModel):
    """Structured inspection snapshot of a session and its LangGraph checkpoint."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    session: TaskSession
    pending_nodes: tuple[str, ...] = ()
    is_interrupted: bool = False
    ambiguous_sections: list[AmbiguousMathSection] = Field(default_factory=list)
    draft_tex: str | None = None
    critique: CritiqueReport | None = None
    draft_attempts: int | None = None
    patch_attempts: int | None = None
    human_notes: str | None = None
    human_overrides: list[HumanOverrideRecord] = Field(default_factory=list)


class PipelineOrchestrator:
    """Async orchestration service managing full pipeline dispatch and session lifecycles."""

    def __init__(
        self,
        *,
        session_manager: SessionStore | None = None,
        preprocessor: LecturePreprocessor | None = None,
        conspect_graph: CompiledStateGraph[ConspectState, Any, ConspectState, ConspectState]
        | None = None,
        llm_client: LlmClient | None = None,
        critic_llm_client: LlmClient | None = None,
        patcher_llm_client: LlmClient | None = None,
        tex_compiler: TexCompiler | None = None,
        checkpointer: BaseCheckpointSaver[Any] | None = None,
        interrupt_before: InterruptTarget = None,
        interrupt_after: InterruptTarget = None,
        default_hitl_policy: HitlPolicy | None = None,
        max_concurrent_tasks: int | None = None,
        event_observer: PipelineEventObserver | None = None,
        runtime_config_store: RuntimeConfigProvider | None = None,
    ) -> None:
        if conspect_graph is not None and any(
            arg is not None
            for arg in (
                llm_client,
                critic_llm_client,
                patcher_llm_client,
                checkpointer,
                interrupt_before,
                interrupt_after,
            )
        ):
            msg = (
                "Pass either 'conspect_graph' or LLM/checkpointer/interrupt construction "
                "arguments, not both."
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
            interrupt_before=interrupt_before,
            interrupt_after=interrupt_after,
        )
        self._tasks: dict[str, asyncio.Task[TaskSession]] = {}
        self._policies: dict[str, HitlPolicy] = {}
        self._runtime_config_store = runtime_config_store
        self._session_runtime_configs: dict[str, RuntimeConfig] = {}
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

    def attach_checkpointer(self, checkpointer: BaseCheckpointSaver[Any]) -> None:
        """Attach or replace the LangGraph checkpointer on the compiled conspect graph."""
        self._conspect_graph.checkpointer = checkpointer

    @property
    def active_task_count(self) -> int:
        """Return count of currently running background orchestration tasks."""
        return sum(1 for task in self._tasks.values() if not task.done())

    @property
    def tex_compiler(self) -> TexCompiler | None:
        """Return configured TeX compiler adapter, if any."""
        return self._tex_compiler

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
        runtime_config = await self._resolve_runtime_config()
        resolved_policy = hitl_policy or (
            self._build_hitl_policy_from_runtime(runtime_config)
            if runtime_config is not None
            else self._default_hitl_policy
        )
        self._validate_policy_for_graph(resolved_policy)

        session = await self.session_manager.create_session(
            session_id=session_id,
            thread_id=thread_id,
            video_path=resolved_video_path,
            course_metadata=course_metadata,
        )
        self._policies[session.session_id] = resolved_policy
        if runtime_config is not None:
            self._session_runtime_configs[session.session_id] = runtime_config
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
                runtime_config=runtime_config,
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
        runtime_config = await self._resolve_runtime_config()
        resolved_policy = hitl_policy or (
            self._build_hitl_policy_from_runtime(runtime_config)
            if runtime_config is not None
            else self._default_hitl_policy
        )
        self._validate_policy_for_graph(resolved_policy)

        session = await self.session_manager.create_session(
            session_id=session_id,
            thread_id=thread_id,
            course_metadata=lecture.course_metadata,
            lecture=lecture,
        )
        self._policies[session.session_id] = resolved_policy
        if runtime_config is not None:
            self._session_runtime_configs[session.session_id] = runtime_config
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
                runtime_config=runtime_config,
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

    async def get_checkpoint_inspection(self, session_id: str) -> CheckpointInspection:
        """Inspect current session state, pending LangGraph nodes, and ambiguous math blocks."""
        session = await self.session_manager.get_session(session_id)
        policy = self._policies.get(session_id, self._default_hitl_policy)
        config = self._build_graph_config(session.thread_id)
        snapshot = await self._get_graph_snapshot(config)

        pending_nodes = tuple(snapshot.next) if snapshot is not None and snapshot.next else ()
        values: Mapping[str, Any] = (
            snapshot.values if snapshot is not None and isinstance(snapshot.values, Mapping) else {}
        )

        lecture = values.get("lecture") or session.lecture
        critique = values.get("critique") if "critique" in values else session.critique
        ambiguous_sections = (
            extract_ambiguous_math_sections(
                lecture,
                critique,
                confidence_threshold=policy.confidence_threshold,
            )
            if isinstance(lecture, LectureDTC)
            else []
        )

        raw_overrides = values.get("human_overrides")
        human_overrides = (
            [item for item in raw_overrides if isinstance(item, HumanOverrideRecord)]
            if isinstance(raw_overrides, list)
            else []
        )

        return CheckpointInspection(
            session=session,
            pending_nodes=pending_nodes,
            is_interrupted=bool(pending_nodes),
            ambiguous_sections=ambiguous_sections,
            draft_tex=values.get("draft_tex") if "draft_tex" in values else session.draft_tex,
            critique=critique,
            draft_attempts=values.get("draft_attempts"),
            patch_attempts=values.get("patch_attempts"),
            human_notes=values.get("human_notes")
            if "human_notes" in values
            else session.human_notes,
            human_overrides=human_overrides,
        )

    async def inject_overrides(
        self,
        session_id: str,
        *,
        edited_tex: str | None = None,
        block_overrides: Sequence[DTCBlockOverride] | None = None,
        approve_critique: bool = False,
        critique_override: CritiqueReport | None = None,
        human_notes: str | None = None,
        state_updates: Mapping[str, Any] | None = None,
        as_node: str | None = None,
        reason: str | None = None,
    ) -> TaskSession:
        """Stage user overrides and state edits into a ``HITL_PAUSE`` session without resuming."""
        self._ensure_not_running(session_id)
        session = await self.session_manager.get_session(session_id)
        if session.status != SessionStatus.HITL_PAUSE:
            raise InvalidStateTransitionError(session_id, session.status, SessionStatus.HITL_PAUSE)

        config = self._build_graph_config(session.thread_id)
        pending_nodes = await self._get_pending_graph_nodes(config)
        updated_lecture, injected_state, resolved_as_node = self._prepare_state_injection(
            lecture=session.lecture,
            pending_nodes=pending_nodes,
            approved=True,
            edited_tex=edited_tex,
            block_overrides=block_overrides,
            approve_critique=approve_critique,
            critique_override=critique_override,
            human_notes=human_notes,
            state_updates=state_updates,
            as_node=as_node,
            reason=reason,
        )

        updated_pending = list(pending_nodes)
        if pending_nodes and injected_state:
            await self._conspect_graph.aupdate_state(
                config,
                injected_state,
                as_node=resolved_as_node,
            )
            updated_pending = list(await self._get_pending_graph_nodes(config))

        if injected_state:
            await self._notify_graph_node_update(
                session_id=session_id,
                thread_id=session.thread_id,
                node_name="hitl_override",
                state_update=injected_state,
            )

        return await self.session_manager.update_hitl_artifacts(
            session_id,
            lecture=updated_lecture if updated_lecture is not session.lecture else _UNSET,
            draft_tex=injected_state.get("draft_tex", _UNSET),
            critique=injected_state.get("critique", _UNSET),
            human_notes=injected_state.get("human_notes", _UNSET),
            pending_nodes=updated_pending if pending_nodes else _UNSET,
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
        block_overrides: Sequence[DTCBlockOverride] | None = None,
        approve_critique: bool = False,
        critique_override: CritiqueReport | None = None,
        human_notes: str | None = None,
        state_updates: Mapping[str, Any] | None = None,
        as_node: str | None = None,
    ) -> TaskSession:
        """Resume a session paused in ``SessionStatus.HITL_PAUSE``.

        Supports rejecting the draft (-> ``FAILED``), approving an existing compiled PDF
        (-> ``COMPLETED``), resuming a post-preprocessing pause or interrupted LangGraph
        thread with state injection (-> ``AGENT_LOOP``), and recompiling human-edited LaTeX.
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
                human_notes=human_notes if human_notes is not None else _UNSET,
                error_message=rejection_reason,
            )

        config = self._build_graph_config(session.thread_id)
        pending_nodes = await self._get_pending_graph_nodes(config)
        policy = self._policies.get(session_id, self._default_hitl_policy)

        updated_lecture, injected_state, resolved_as_node = self._prepare_state_injection(
            lecture=session.lecture,
            pending_nodes=pending_nodes,
            approved=approved,
            edited_tex=edited_tex,
            block_overrides=block_overrides,
            approve_critique=approve_critique,
            critique_override=critique_override,
            human_notes=human_notes,
            state_updates=state_updates,
            as_node=as_node,
            reason=reason,
        )

        # Case 1: Paused right after preprocessing before entering the conspect graph.
        if session.conspect_status is None and session.draft_tex is None and not pending_nodes:
            if updated_lecture is None:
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
                lecture=updated_lecture,
                human_notes=injected_state.get("human_notes", _UNSET),
            )
            initial_state = create_initial_conspect_state(
                updated_lecture,
                max_draft_attempts=max_draft_attempts,
                max_patch_attempts=max_patch_attempts,
            )
            for key, value in injected_state.items():
                if key != "lecture":
                    initial_state[key] = value  # type: ignore[literal-required]

            with langfuse_trace_scope(
                session_id=session_id,
                thread_id=session.thread_id,
                lecture=updated_lecture,
                trace_name="nestor.resume",
            ):
                return await self._run_conspect_stage(
                    session_id=session_id,
                    thread_id=session.thread_id,
                    lecture=updated_lecture,
                    policy=policy,
                    graph_input=initial_state,
                )

        # Case 2: LangGraph paused mid-execution on a checkpointer interrupt.
        if pending_nodes:
            if updated_lecture is None:
                msg = f"Session '{session_id}' has no LectureDTC payload to resume."
                return await self._transition(
                    session_id,
                    SessionStatus.FAILED,
                    reason="Missing LectureDTC payload on interrupted graph resume",
                    error_message=msg,
                )

            effective_tex = injected_state.get("draft_tex", session.draft_tex)
            await self._transition(
                session_id,
                SessionStatus.AGENT_LOOP,
                reason=reason or "Resuming interrupted conspect graph",
                lecture=updated_lecture,
                draft_tex=effective_tex,
                critique=injected_state.get("critique", _UNSET),
                human_notes=injected_state.get("human_notes", _UNSET),
            )
            if injected_state:
                await self._conspect_graph.aupdate_state(
                    config,
                    injected_state,
                    as_node=resolved_as_node,
                )
                await self._notify_graph_node_update(
                    session_id=session_id,
                    thread_id=session.thread_id,
                    node_name="hitl_override",
                    state_update=injected_state,
                )

            with langfuse_trace_scope(
                session_id=session_id,
                thread_id=session.thread_id,
                lecture=updated_lecture,
                trace_name="nestor.resume",
            ):
                return await self._run_conspect_stage(
                    session_id=session_id,
                    thread_id=session.thread_id,
                    lecture=updated_lecture,
                    policy=policy,
                    graph_input=None,
                )

        # Case 3: Post-loop HITL edit or explicit recompilation requested.
        if edited_tex is not None or recompile:
            tex_to_compile = edited_tex if edited_tex is not None else (session.draft_tex or "")
            await self._transition(
                session_id,
                SessionStatus.AGENT_LOOP,
                reason=reason or "Recompiling LaTeX after Human-in-the-Loop review",
                lecture=updated_lecture if updated_lecture is not None else _UNSET,
                draft_tex=tex_to_compile,
                human_notes=injected_state.get("human_notes", _UNSET),
            )
            return await self._compile_edited_tex(
                session_id=session_id,
                thread_id=session.thread_id,
                lecture=updated_lecture,
                draft_tex=tex_to_compile,
                existing_trace=session.execution_trace,
            )

        # Case 4: Approved existing compiled output as-is.
        if session.pdf_bytes:
            return await self._transition(
                session_id,
                SessionStatus.COMPLETED,
                reason=reason or "Approved during Human-in-the-Loop review",
                lecture=updated_lecture if updated_lecture is not None else _UNSET,
                human_notes=injected_state.get("human_notes", _UNSET),
            )

        return await self._transition(
            session_id,
            SessionStatus.FAILED,
            reason="No compiled PDF available upon HITL approval",
            error_message="Cannot complete session without a compiled PDF artifact.",
        )

    async def retry_session(
        self,
        session_id: str,
        *,
        video_path: Path | str | None = None,
        hitl_policy: HitlPolicy | None = None,
        max_draft_attempts: int = DEFAULT_MAX_DRAFT_ATTEMPTS,
        max_patch_attempts: int = DEFAULT_MAX_PATCH_ATTEMPTS,
        reason: str | None = None,
    ) -> TaskSession:
        """Reset a ``FAILED`` session and re-dispatch pipeline execution."""
        self._validate_budgets(max_draft_attempts, max_patch_attempts)
        self._ensure_not_running(session_id)

        existing = await self.session_manager.get_session(session_id)
        runtime_config = await self._resolve_runtime_config()
        resolved_policy = hitl_policy or (
            self._build_hitl_policy_from_runtime(runtime_config)
            if runtime_config is not None
            else self._policies.get(session_id, self._default_hitl_policy)
        )
        self._validate_policy_for_graph(resolved_policy)

        updated_course_metadata = existing.course_metadata
        if video_path is not None and updated_course_metadata is not None:
            resolved_name = Path(video_path).stem.replace("_", " ").replace("-", " ").strip()
            if resolved_name:
                updated_course_metadata = updated_course_metadata.model_copy(
                    update={"lecture_title": resolved_name}
                )

        reset_session = await self.session_manager.reset_for_retry(
            session_id,
            video_path=Path(video_path) if video_path is not None else _UNSET,
            course_metadata=updated_course_metadata
            if updated_course_metadata is not existing.course_metadata
            else _UNSET,
            reason=reason
            or (
                "Replacing source video and restarting pipeline"
                if video_path is not None
                else "Retrying failed pipeline session"
            ),
        )

        self._policies[session_id] = resolved_policy
        if runtime_config is not None:
            self._session_runtime_configs[session_id] = runtime_config
        await self._notify_session_transition(reset_session)

        if reset_session.video_path is not None:
            self._spawn_task(
                session_id,
                self._execute_full_pipeline(
                    session_id=reset_session.session_id,
                    thread_id=reset_session.thread_id,
                    video_path=reset_session.video_path,
                    course_metadata=reset_session.course_metadata,
                    policy=resolved_policy,
                    max_draft_attempts=max_draft_attempts,
                    max_patch_attempts=max_patch_attempts,
                    runtime_config=runtime_config,
                ),
            )
            return reset_session

        if reset_session.lecture is not None:
            self._spawn_task(
                session_id,
                self._execute_conspect_only(
                    session_id=reset_session.session_id,
                    thread_id=reset_session.thread_id,
                    lecture=reset_session.lecture,
                    policy=resolved_policy,
                    max_draft_attempts=max_draft_attempts,
                    max_patch_attempts=max_patch_attempts,
                    runtime_config=runtime_config,
                ),
            )
            return reset_session

        msg = f"Session '{session_id}' has neither a video_path nor LectureDTC to retry."
        raise ValueError(msg)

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

    async def delete_session(
        self,
        session_id: str,
        *,
        upload_dir: Path | None = None,
    ) -> None:
        """Cancel any active task, delete session state, and remove managed upload files."""
        session = await self.session_manager.get_session(session_id)

        task = self._tasks.get(session_id)
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task

        self._tasks.pop(session_id, None)
        self._policies.pop(session_id, None)
        self._session_runtime_configs.pop(session_id, None)

        await self.session_manager.delete_session(session_id)

        if upload_dir is not None and session.video_path is not None:
            resolved_upload_dir = upload_dir.resolve()
            resolved_video_path = session.video_path.resolve()
            if resolved_video_path.is_relative_to(resolved_upload_dir):
                resolved_video_path.unlink(missing_ok=True)
                parent_dir = resolved_video_path.parent
                if parent_dir != resolved_upload_dir and parent_dir.is_relative_to(
                    resolved_upload_dir
                ):
                    with contextlib.suppress(OSError):
                        parent_dir.rmdir()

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
        runtime_config: RuntimeConfig | None = None,
    ) -> TaskSession:
        try:
            async with self._acquire_slot():
                with langfuse_trace_scope(
                    session_id=session_id,
                    thread_id=thread_id,
                    course_metadata=course_metadata,
                    trace_name="nestor.pipeline",
                ):
                    await self._transition(
                        session_id,
                        SessionStatus.PREPROCESSING,
                        reason="Starting lecture preprocessing",
                    )
                    await self._notify_stage_progress(
                        session_id=session_id,
                        stage="preprocessing",
                        progress=5,
                        detail="Starting audio & video extraction",
                    )
                    prep_kwargs: dict[str, Any] = {"course_metadata": course_metadata}
                    if runtime_config is not None:
                        prep_kwargs["fps"] = runtime_config.fps
                        prep_kwargs["batch_duration"] = runtime_config.segment_duration
                        prep_kwargs["multimodal_model"] = runtime_config.multimodal_model

                    async def _on_prep_progress(
                        progress: int,
                        detail: str | None = None,
                        batch_index: int | None = None,
                        total_batches: int | None = None,
                    ) -> None:
                        await self._notify_stage_progress(
                            session_id=session_id,
                            stage="preprocessing",
                            progress=progress,
                            detail=detail,
                            batch_index=batch_index,
                            total_batches=total_batches,
                        )

                    process_params = inspect.signature(self._preprocessor.process).parameters
                    if "on_progress" in process_params or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in process_params.values()
                    ):
                        prep_kwargs["on_progress"] = _on_prep_progress

                    prep_result = await self._preprocessor.process(
                        video_path,
                        **prep_kwargs,
                    )
                    await self._notify_stage_progress(
                        session_id=session_id,
                        stage="preprocessing",
                        progress=100,
                        detail="Preprocessing complete",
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
                        runtime_config=runtime_config,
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
        runtime_config: RuntimeConfig | None = None,
    ) -> TaskSession:
        try:
            async with self._acquire_slot():
                with langfuse_trace_scope(
                    session_id=session_id,
                    thread_id=thread_id,
                    lecture=lecture,
                    trace_name="nestor.conspect",
                ):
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
                        runtime_config=runtime_config,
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
        runtime_config: RuntimeConfig | None = None,
    ) -> TaskSession:
        resolved_runtime = runtime_config or self._session_runtime_configs.get(session_id)
        config = self._build_graph_config(
            thread_id,
            session_id=session_id,
            lecture=lecture,
            runtime_config=resolved_runtime,
        )
        runtime_before, runtime_after = (
            self._resolve_runtime_interrupts(policy, lecture)
            if graph_input is not None
            else (None, None)
        )
        final_state = await self._execute_graph_streaming(
            session_id=session_id,
            thread_id=thread_id,
            graph_input=graph_input,
            config=config,
            interrupt_before=runtime_before,
            interrupt_after=runtime_after,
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
                pending_nodes=list(pending_nodes),
                **artifacts,
            )

        conspect_status = artifacts["conspect_status"]
        pdf_bytes = artifacts["pdf_bytes"]
        if conspect_status == ConspectStatus.FAILED or not pdf_bytes:
            err_msg = (
                artifacts["error_message"]
                or "Conspect generation failed without producing a PDF artifact."
            )
            artifacts["error_message"] = err_msg
            artifacts["pdf_bytes"] = None
            return await self._transition(
                session_id,
                SessionStatus.FAILED,
                reason="Conspect generation failed",
                **artifacts,
            )

        effective_lecture = final_state.get("lecture")
        lecture_for_policy = (
            effective_lecture if isinstance(effective_lecture, LectureDTC) else lecture
        )
        hitl_reason = policy.evaluate_post_agent_loop(lecture_for_policy, artifacts["critique"])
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
        compiled_pdf = compile_update.get("pdf_bytes")
        if compile_update["status"] == ConspectStatus.COMPLETED and compiled_pdf:
            return await self._transition(
                session_id,
                SessionStatus.COMPLETED,
                reason="Human-edited LaTeX compiled successfully",
                draft_tex=draft_tex,
                pdf_bytes=compiled_pdf,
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
        pending_nodes: list[str] | None = _UNSET,
        human_notes: str | None = _UNSET,
        hitl_reason: str | None = _UNSET,
        error_message: str | None = _UNSET,
    ) -> TaskSession:
        if to_status == SessionStatus.COMPLETED:
            effective_pdf = pdf_bytes
            if effective_pdf is _UNSET:
                current = await self.session_manager.get_session(session_id)
                effective_pdf = current.pdf_bytes
            if not effective_pdf:
                logger.error(
                    "Refusing COMPLETED transition for session '%s': missing or empty pdf_bytes.",
                    session_id,
                )
                to_status = SessionStatus.FAILED
                reason = reason or "Missing compiled PDF artifact"
                conspect_status = ConspectStatus.FAILED
                pdf_bytes = None
                if error_message is _UNSET or not error_message:
                    error_message = (
                        "Cannot complete session without a non-empty compiled PDF artifact."
                    )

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
            pending_nodes=pending_nodes,
            human_notes=human_notes,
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
        interrupt_before: list[str] | None = None,
        interrupt_after: list[str] | None = None,
    ) -> Mapping[str, Any]:
        if not hasattr(self._conspect_graph, "astream"):
            return await self._conspect_graph.ainvoke(
                graph_input,
                config=config,
                interrupt_before=interrupt_before,
                interrupt_after=interrupt_after,
            )

        accumulated_state: dict[str, Any] = dict(graph_input) if graph_input is not None else {}
        async for chunk in self._conspect_graph.astream(
            graph_input,
            config=config,
            stream_mode="updates",
            interrupt_before=interrupt_before,
            interrupt_after=interrupt_after,
        ):
            if not isinstance(chunk, Mapping):
                continue
            for node_name, node_update in chunk.items():
                if node_name.startswith("__") or not isinstance(node_update, Mapping):
                    continue
                self._merge_state_update(accumulated_state, node_update)
                enriched_update = dict(node_update)
                for key in (
                    "max_draft_attempts",
                    "max_patch_attempts",
                    "draft_attempts",
                    "patch_attempts",
                ):
                    if key not in enriched_update and key in accumulated_state:
                        enriched_update[key] = accumulated_state[key]
                await self._notify_graph_node_update(
                    session_id=session_id,
                    thread_id=thread_id,
                    node_name=node_name,
                    state_update=enriched_update,
                )

        snapshot = await self._get_graph_snapshot(config)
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

    async def _notify_stage_progress(
        self,
        *,
        session_id: str,
        stage: str,
        progress: int,
        detail: str | None = None,
        batch_index: int | None = None,
        total_batches: int | None = None,
    ) -> None:
        if not self._observers:
            return
        for observer in tuple(self._observers):
            if not hasattr(observer, "on_stage_progress"):
                continue
            try:
                await observer.on_stage_progress(
                    session_id,
                    stage,
                    progress,
                    detail,
                    batch_index=batch_index,
                    total_batches=total_batches,
                )
            except Exception:
                logger.warning(
                    "Pipeline observer '%s' failed during on_stage_progress (%s) for session '%s'",
                    type(observer).__name__,
                    stage,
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

    async def _get_graph_snapshot(self, config: dict[str, Any]) -> Any:
        if getattr(self._conspect_graph, "checkpointer", None) is None:
            return None
        try:
            return await self._conspect_graph.aget_state(config)  # type: ignore[arg-type]
        except Exception:
            return None

    async def _get_pending_graph_nodes(self, config: dict[str, Any]) -> tuple[str, ...]:
        snapshot = await self._get_graph_snapshot(config)
        if snapshot is None or not snapshot.next:
            return ()
        return tuple(snapshot.next)

    def _validate_policy_for_graph(self, policy: HitlPolicy) -> None:
        wants_interrupts = bool(
            policy.interrupt_before
            or policy.interrupt_after
            or policy.pause_before_compile_on_ambiguous_math
        )
        if wants_interrupts and getattr(self._conspect_graph, "checkpointer", None) is None:
            msg = "HitlPolicy interrupt checkpoints require a checkpointer on the conspect graph."
            raise ValueError(msg)

    def _resolve_runtime_interrupts(
        self,
        policy: HitlPolicy,
        lecture: LectureDTC,
    ) -> tuple[Any, Any]:
        policy_before = list(policy.interrupt_before)
        if (
            policy.pause_before_compile_on_ambiguous_math
            and NODE_COMPILER not in policy_before
            and extract_ambiguous_math_sections(
                lecture,
                confidence_threshold=policy.confidence_threshold,
            )
        ):
            policy_before.append(NODE_COMPILER)

        compile_before = getattr(self._conspect_graph, "interrupt_before_nodes", None)
        if not policy_before:
            runtime_before: Any = None
        elif compile_before == "*":
            runtime_before = "*"
        else:
            merged_before = list(compile_before or ())
            for node_name in policy_before:
                if node_name not in merged_before:
                    merged_before.append(node_name)
            runtime_before = merged_before

        compile_after = getattr(self._conspect_graph, "interrupt_after_nodes", None)
        if not policy.interrupt_after:
            runtime_after: Any = None
        elif compile_after == "*":
            runtime_after = "*"
        else:
            merged_after = list(compile_after or ())
            for node_name in policy.interrupt_after:
                if node_name not in merged_after:
                    merged_after.append(node_name)
            runtime_after = merged_after

        return runtime_before, runtime_after

    def _prepare_state_injection(
        self,
        *,
        lecture: LectureDTC | None,
        pending_nodes: tuple[str, ...],
        approved: bool,
        edited_tex: str | None,
        block_overrides: Sequence[DTCBlockOverride] | None,
        approve_critique: bool,
        critique_override: CritiqueReport | None,
        human_notes: str | None,
        state_updates: Mapping[str, Any] | None,
        as_node: str | None,
        reason: str | None,
    ) -> tuple[LectureDTC | None, dict[str, Any], str | None]:
        if approve_critique and critique_override is not None:
            msg = "Pass either 'approve_critique=True' or 'critique_override', not both."
            raise ValueError(msg)

        graph_nodes = getattr(self._conspect_graph, "nodes", None)
        if as_node is not None and isinstance(graph_nodes, Mapping) and as_node not in graph_nodes:
            msg = f"Unknown graph node '{as_node}' specified for 'as_node'."
            raise ValueError(msg)

        injected: dict[str, Any] = {}
        if state_updates:
            invalid_keys = sorted(set(state_updates.keys()) - INJECTABLE_STATE_KEYS)
            if invalid_keys:
                msg = f"Unsupported state_updates key(s): {', '.join(invalid_keys)}."
                raise ValueError(msg)
            injected.update(state_updates)

        updated_lecture = lecture
        overridden_indices: list[int] = []
        if block_overrides:
            if updated_lecture is None:
                msg = "Cannot apply block_overrides without a LectureDTC on the session."
                raise ValueError(msg)
            updated_lecture = apply_block_overrides(updated_lecture, block_overrides)
            overridden_indices = sorted(item.block_index for item in block_overrides)
            injected["lecture"] = updated_lecture

        if edited_tex is not None:
            injected["draft_tex"] = edited_tex

        critique_overridden = False
        resolved_critique: CritiqueReport | None = None
        if approve_critique:
            resolved_critique = CritiqueReport(
                accepted=True,
                summary=reason or "Approved via manual human override.",
                issues=[],
            )
            injected["critique"] = resolved_critique
            critique_overridden = True
        elif critique_override is not None:
            resolved_critique = critique_override
            injected["critique"] = resolved_critique
            critique_overridden = True

        if human_notes is not None:
            injected["human_notes"] = human_notes

        resolved_as_node = as_node
        if (
            resolved_as_node is None
            and resolved_critique is not None
            and resolved_critique.accepted
            and pending_nodes == (NODE_DRAFTING,)
            and isinstance(graph_nodes, Mapping)
            and NODE_CRITIC in graph_nodes
        ):
            resolved_as_node = NODE_CRITIC

        if (
            edited_tex is not None
            or overridden_indices
            or critique_overridden
            or human_notes is not None
            or bool(state_updates)
        ):
            record = HumanOverrideRecord(
                approved=approved,
                edited_tex_applied=edited_tex is not None,
                block_indices_overridden=overridden_indices,
                critique_overridden=critique_overridden,
                comment=human_notes or reason,
            )
            existing_records = injected.get("human_overrides")
            if isinstance(existing_records, list):
                injected["human_overrides"] = [*existing_records, record]
            else:
                injected["human_overrides"] = [record]

        return updated_lecture, injected, resolved_as_node

    async def _resolve_runtime_config(self) -> RuntimeConfig | None:
        if self._runtime_config_store is None:
            return None
        return await self._runtime_config_store.get_config()

    def _build_hitl_policy_from_runtime(self, runtime_config: RuntimeConfig) -> HitlPolicy:
        return HitlPolicy(
            pause_after_preprocessing=runtime_config.hitl_pause_after_preprocessing,
            pause_on_low_confidence=runtime_config.hitl_pause_on_low_confidence,
            pause_before_compile_on_ambiguous_math=(
                runtime_config.hitl_pause_before_compile_on_ambiguous_math
            ),
            confidence_threshold=runtime_config.hitl_confidence_threshold,
            pause_on_unresolved_critique=runtime_config.hitl_pause_on_unresolved_critique,
            pause_before_completion=runtime_config.hitl_pause_before_completion,
            interrupt_before=self._default_hitl_policy.interrupt_before,
            interrupt_after=self._default_hitl_policy.interrupt_after,
        )

    @staticmethod
    def _build_graph_config(
        thread_id: str,
        *,
        session_id: str | None = None,
        lecture: LectureDTC | None = None,
        runtime_config: RuntimeConfig | None = None,
    ) -> dict[str, Any]:
        configurable: dict[str, Any] = {"thread_id": thread_id}
        if runtime_config is not None:
            configurable["drafting_model"] = runtime_config.llm_drafting_model
            configurable["drafting_temperature"] = runtime_config.llm_drafting_temperature
            configurable["critic_model"] = runtime_config.llm_critic_model
            configurable["critic_temperature"] = runtime_config.llm_critic_temperature
            configurable["patcher_model"] = runtime_config.llm_patcher_model
            configurable["patcher_temperature"] = runtime_config.llm_patcher_temperature
        config: dict[str, Any] = {"configurable": configurable}
        callbacks = build_langgraph_callbacks()
        if callbacks:
            config["callbacks"] = callbacks
        if session_id is not None:
            attrs = build_lecture_trace_attributes(
                session_id=session_id,
                thread_id=thread_id,
                lecture=lecture,
            )
            config["metadata"] = build_langgraph_trace_metadata(attrs)
        return config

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
            "human_notes": final_state.get("human_notes"),
            "error_message": final_state.get("error_message"),
        }
