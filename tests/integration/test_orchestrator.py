"""Integration tests for PipelineOrchestrator async dispatch and lifecycle management."""

import asyncio
from pathlib import Path

import pytest

from nestor.adapters.outbound.compiler.fake import MINIMAL_VALID_PDF_BYTES, FakeTexCompiler
from nestor.adapters.outbound.ffmpeg.fake import FakeAudioProcessor
from nestor.adapters.outbound.ffmpeg.fake_video import FakeVideoProcessor
from nestor.adapters.outbound.llm.fake import FakeLlmClient
from nestor.adapters.outbound.llm.fake_multimodal import FakeMultimodalBatchExtractor
from nestor.domain.contracts.dtc import (
    CourseMetadata,
    DTCBlock,
    DTCBlockMetadata,
    LectureDTC,
    TimeRange,
)
from nestor.pipeline.conspect.graph import (
    NODE_COMPILER,
    NODE_CRITIC,
    NODE_DRAFTING,
    build_conspect_graph,
    create_memory_checkpointer,
)
from nestor.pipeline.conspect.nodes.drafting import build_canonical_preamble
from nestor.pipeline.conspect.state import (
    ConspectStatus,
    CritiqueIssue,
    CritiqueReport,
    CritiqueSeverity,
    DTCBlockOverride,
)
from nestor.pipeline.orchestrator import HitlPolicy, PipelineOrchestrator
from nestor.pipeline.preprocessing import LecturePreprocessor
from nestor.pipeline.session import (
    InvalidStateTransitionError,
    SessionNotFoundError,
    SessionStatus,
)
from nestor.ports.audio import AudioExecutionError
from nestor.ports.compiler import CompilationResult, LatexErrorKind


def _valid_tex(metadata: CourseMetadata) -> str:
    preamble = build_canonical_preamble(metadata)
    return (
        f"{preamble}\n"
        "\\begin{document}\n"
        "\\section{Poisson Integral}\n"
        "$\\int_0^\\infty e^{-x^2} dx = \\frac{\\sqrt{\\pi}}{2}$.\n"
        "\\end{document}\n"
    )


@pytest.fixture
def lecture_video_file(tmp_path: Path) -> Path:
    """Create a minimal synthetic MP4 file for orchestration tests."""
    video_path = tmp_path / "lecture_01.mp4"
    video_path.write_bytes(b"\x00\x00\x00\x1cftypisom\x00\x00\x02\x00isomiso2mp41")
    return video_path


def _make_preprocessor(
    *,
    audio_processor: FakeAudioProcessor | None = None,
    video_processor: FakeVideoProcessor | None = None,
    multimodal_extractor: FakeMultimodalBatchExtractor | None = None,
) -> LecturePreprocessor:
    return LecturePreprocessor(
        audio_processor=audio_processor
        or FakeAudioProcessor(default_segment_count=1, default_segment_duration=120.0),
        video_processor=video_processor
        or FakeVideoProcessor(default_batch_count=1, default_frames_per_batch=5),
        multimodal_extractor=multimodal_extractor or FakeMultimodalBatchExtractor(),
    )


class TestPipelineOrchestratorDispatch:
    """Verifies async full-pipeline dispatch, artifact persistence, and error handling."""

    @pytest.mark.asyncio
    async def test_async_dispatch_full_pipeline_green_path(
        self,
        lecture_video_file: Path,
        sample_course_metadata: CourseMetadata,
    ) -> None:
        """dispatch() returns PENDING immediately and completes full pipeline asynchronously."""
        clean_tex = _valid_tex(sample_course_metadata)
        drafting_llm = FakeLlmClient(responses=[clean_tex])
        critic_llm = FakeLlmClient(
            responses=[CritiqueReport(accepted=True, summary="Verified", issues=[])]
        )
        tex_compiler = FakeTexCompiler()

        orchestrator = PipelineOrchestrator(
            preprocessor=_make_preprocessor(),
            llm_client=drafting_llm,
            critic_llm_client=critic_llm,
            tex_compiler=tex_compiler,
        )

        dispatched = await orchestrator.dispatch(
            lecture_video_file,
            course_metadata=sample_course_metadata,
            session_id="full-green-1",
        )
        assert dispatched.status == SessionStatus.PENDING
        assert dispatched.session_id == "full-green-1"

        completed = await orchestrator.wait_for_session(dispatched.session_id)
        assert completed.status == SessionStatus.COMPLETED
        assert completed.is_terminal is True
        assert completed.lecture is not None
        assert completed.preprocessing_telemetry is not None
        assert completed.conspect_status == ConspectStatus.COMPLETED
        assert completed.pdf_bytes == MINIMAL_VALID_PDF_BYTES
        assert completed.draft_tex == clean_tex
        assert completed.execution_trace == [NODE_DRAFTING, NODE_CRITIC, NODE_COMPILER]
        assert [ev.to_status for ev in completed.state_history] == [
            SessionStatus.PENDING,
            SessionStatus.PREPROCESSING,
            SessionStatus.AGENT_LOOP,
            SessionStatus.COMPLETED,
        ]
        assert orchestrator.active_task_count == 0

    @pytest.mark.asyncio
    async def test_dispatch_from_lecture_skips_preprocessing(
        self,
        synthetic_lecture: LectureDTC,
    ) -> None:
        """dispatch_from_lecture() enters AGENT_LOOP directly and completes."""
        clean_tex = _valid_tex(synthetic_lecture.course_metadata)
        orchestrator = PipelineOrchestrator(
            llm_client=FakeLlmClient(responses=[clean_tex]),
            critic_llm_client=FakeLlmClient(
                responses=[CritiqueReport(accepted=True, summary="OK", issues=[])]
            ),
            tex_compiler=FakeTexCompiler(),
        )

        dispatched = await orchestrator.dispatch_from_lecture(synthetic_lecture)
        completed = await orchestrator.wait_for_session(dispatched.session_id)

        assert completed.status == SessionStatus.COMPLETED
        assert completed.preprocessing_telemetry is None
        assert completed.pdf_bytes == MINIMAL_VALID_PDF_BYTES
        assert [ev.to_status for ev in completed.state_history] == [
            SessionStatus.PENDING,
            SessionStatus.AGENT_LOOP,
            SessionStatus.COMPLETED,
        ]

    @pytest.mark.asyncio
    async def test_preprocessing_failure_transitions_to_failed(
        self,
        tmp_path: Path,
        lecture_video_file: Path,
    ) -> None:
        """Missing files or media adapter errors mark session FAILED with diagnostic message."""
        orchestrator_missing = PipelineOrchestrator(preprocessor=_make_preprocessor())
        missing_session = await orchestrator_missing.execute(tmp_path / "does_not_exist.mp4")

        assert missing_session.status == SessionStatus.FAILED
        assert missing_session.error_message is not None
        assert "FileNotFoundError" in missing_session.error_message
        assert [ev.to_status for ev in missing_session.state_history] == [
            SessionStatus.PENDING,
            SessionStatus.PREPROCESSING,
            SessionStatus.FAILED,
        ]

        failing_audio = FakeAudioProcessor(error_to_raise=AudioExecutionError("ffmpeg crashed"))
        orchestrator_audio_err = PipelineOrchestrator(
            preprocessor=_make_preprocessor(audio_processor=failing_audio)
        )
        audio_failed = await orchestrator_audio_err.execute(lecture_video_file)

        assert audio_failed.status == SessionStatus.FAILED
        assert "AudioExecutionError" in (audio_failed.error_message or "")

    @pytest.mark.asyncio
    async def test_agent_loop_compilation_failure_transitions_to_failed(
        self,
        lecture_video_file: Path,
        sample_course_metadata: CourseMetadata,
    ) -> None:
        """Exhausted compiler patching budget transitions AGENT_LOOP -> FAILED."""
        clean_tex = _valid_tex(sample_course_metadata)
        tex_compiler = FakeTexCompiler()
        tex_compiler.enqueue_syntax_error(
            message="Undefined control sequence.",
            line=5,
            kind=LatexErrorKind.UNDEFINED_CONTROL_SEQUENCE,
            context=r"\badmacro",
        )
        tex_compiler.enqueue_syntax_error(
            message="Undefined control sequence.",
            line=5,
            kind=LatexErrorKind.UNDEFINED_CONTROL_SEQUENCE,
            context=r"\badmacro",
        )

        orchestrator = PipelineOrchestrator(
            preprocessor=_make_preprocessor(),
            llm_client=FakeLlmClient(responses=[clean_tex]),
            critic_llm_client=FakeLlmClient(
                responses=[CritiqueReport(accepted=True, summary="OK", issues=[])]
            ),
            patcher_llm_client=FakeLlmClient(responses=[clean_tex]),
            tex_compiler=tex_compiler,
        )

        result = await orchestrator.execute(
            lecture_video_file,
            course_metadata=sample_course_metadata,
            max_patch_attempts=1,
        )

        assert result.status == SessionStatus.FAILED
        assert result.conspect_status == ConspectStatus.FAILED
        assert result.pdf_bytes is None
        assert len(result.compiler_errors) == 1
        assert [ev.to_status for ev in result.state_history] == [
            SessionStatus.PENDING,
            SessionStatus.PREPROCESSING,
            SessionStatus.AGENT_LOOP,
            SessionStatus.FAILED,
        ]

    @pytest.mark.asyncio
    async def test_constructor_and_budget_validation(self, lecture_video_file: Path) -> None:
        """Reject conflicting graph arguments, invalid concurrency, and bad budgets."""
        graph = build_conspect_graph(use_memory_checkpointer=True)
        with pytest.raises(ValueError, match="conspect_graph"):
            PipelineOrchestrator(conspect_graph=graph, llm_client=FakeLlmClient())

        with pytest.raises(ValueError, match="max_concurrent_tasks"):
            PipelineOrchestrator(max_concurrent_tasks=0)

        orchestrator = PipelineOrchestrator()
        with pytest.raises(ValueError, match="max_draft_attempts"):
            await orchestrator.dispatch(lecture_video_file, max_draft_attempts=0)

        with pytest.raises(ValueError, match="max_patch_attempts"):
            await orchestrator.dispatch(lecture_video_file, max_patch_attempts=-1)


class TestHitlPauseAndResume:
    """Verifies HITL_PAUSE triggers, LaTeX edits, approvals, rejections, and interrupts."""

    @pytest.mark.asyncio
    async def test_hitl_pause_before_completion_and_approve(
        self,
        lecture_video_file: Path,
        sample_course_metadata: CourseMetadata,
    ) -> None:
        """pause_before_completion enters HITL_PAUSE and completes upon approval."""
        clean_tex = _valid_tex(sample_course_metadata)
        orchestrator = PipelineOrchestrator(
            preprocessor=_make_preprocessor(),
            llm_client=FakeLlmClient(responses=[clean_tex]),
            critic_llm_client=FakeLlmClient(
                responses=[CritiqueReport(accepted=True, summary="OK", issues=[])]
            ),
            tex_compiler=FakeTexCompiler(),
            default_hitl_policy=HitlPolicy(pause_before_completion=True),
        )

        paused = await orchestrator.execute(
            lecture_video_file,
            course_metadata=sample_course_metadata,
        )
        assert paused.status == SessionStatus.HITL_PAUSE
        assert paused.hitl_reason is not None
        assert paused.pdf_bytes == MINIMAL_VALID_PDF_BYTES

        completed = await orchestrator.resume_session(paused.session_id, approved=True)
        assert completed.status == SessionStatus.COMPLETED
        assert completed.hitl_reason is None
        assert [ev.to_status for ev in completed.state_history] == [
            SessionStatus.PENDING,
            SessionStatus.PREPROCESSING,
            SessionStatus.AGENT_LOOP,
            SessionStatus.HITL_PAUSE,
            SessionStatus.COMPLETED,
        ]

    @pytest.mark.asyncio
    async def test_hitl_pause_on_low_confidence_with_edited_tex_recompile(
        self,
        lecture_video_file: Path,
        sample_course_metadata: CourseMetadata,
    ) -> None:
        """Low-confidence block triggers HITL_PAUSE; edited LaTeX recompiles via AGENT_LOOP."""
        low_conf_blocks = [
            DTCBlock(
                index=0,
                time_range=TimeRange(start=0.0, end=120.0),
                board_content=r"x^2 + y^2 = r^2",
                lector_speech="Уравнение окружности.",
                metadata=DTCBlockMetadata(confidence=0.55, has_formula=True),
            )
        ]
        extractor = FakeMultimodalBatchExtractor(default_blocks=low_conf_blocks)
        clean_tex = _valid_tex(sample_course_metadata)
        edited_tex = clean_tex.replace("Poisson Integral", "Edited Integral")
        tex_compiler = FakeTexCompiler()

        orchestrator = PipelineOrchestrator(
            preprocessor=_make_preprocessor(multimodal_extractor=extractor),
            llm_client=FakeLlmClient(responses=[clean_tex]),
            critic_llm_client=FakeLlmClient(
                responses=[CritiqueReport(accepted=True, summary="OK", issues=[])]
            ),
            tex_compiler=tex_compiler,
        )

        paused = await orchestrator.execute(
            lecture_video_file,
            course_metadata=sample_course_metadata,
            hitl_policy=HitlPolicy(pause_on_low_confidence=True, confidence_threshold=0.75),
        )
        assert paused.status == SessionStatus.HITL_PAUSE
        assert "low-confidence" in (paused.hitl_reason or "")
        assert tex_compiler.call_count == 1

        completed = await orchestrator.resume_session(
            paused.session_id,
            approved=True,
            edited_tex=edited_tex,
        )
        assert completed.status == SessionStatus.COMPLETED
        assert completed.draft_tex == edited_tex
        assert tex_compiler.call_count == 2
        assert tex_compiler.last_call is not None
        assert tex_compiler.last_call.source == edited_tex
        assert [ev.to_status for ev in completed.state_history] == [
            SessionStatus.PENDING,
            SessionStatus.PREPROCESSING,
            SessionStatus.AGENT_LOOP,
            SessionStatus.HITL_PAUSE,
            SessionStatus.AGENT_LOOP,
            SessionStatus.COMPLETED,
        ]

    @pytest.mark.asyncio
    async def test_hitl_pause_on_unresolved_critique_and_rejection(
        self,
        synthetic_lecture: LectureDTC,
    ) -> None:
        """Unresolved critique triggers HITL_PAUSE; human rejection transitions to FAILED."""
        clean_tex = _valid_tex(synthetic_lecture.course_metadata)
        rejected_report = CritiqueReport(
            accepted=False,
            summary="Missing continuity assumption",
            issues=[
                CritiqueIssue(
                    severity=CritiqueSeverity.ERROR,
                    category="hypothesis",
                    description="Theorem requires continuity.",
                )
            ],
        )
        orchestrator = PipelineOrchestrator(
            llm_client=FakeLlmClient(responses=[clean_tex]),
            critic_llm_client=FakeLlmClient(responses=[rejected_report]),
            tex_compiler=FakeTexCompiler(),
        )

        dispatched = await orchestrator.dispatch_from_lecture(
            synthetic_lecture,
            hitl_policy=HitlPolicy(pause_on_unresolved_critique=True),
            max_draft_attempts=1,
        )
        paused = await orchestrator.wait_for_session(dispatched.session_id)
        assert paused.status == SessionStatus.HITL_PAUSE

        failed = await orchestrator.resume_session(
            paused.session_id,
            approved=False,
            reason="Rejected by reviewer due to missing hypothesis",
        )
        assert failed.status == SessionStatus.FAILED
        assert failed.error_message == "Rejected by reviewer due to missing hypothesis"

    @pytest.mark.asyncio
    async def test_hitl_pause_after_preprocessing_and_resume_runs_agent_loop(
        self,
        lecture_video_file: Path,
        sample_course_metadata: CourseMetadata,
    ) -> None:
        """pause_after_preprocessing halts before AGENT_LOOP and resumes into conspect graph."""
        clean_tex = _valid_tex(sample_course_metadata)
        orchestrator = PipelineOrchestrator(
            preprocessor=_make_preprocessor(),
            llm_client=FakeLlmClient(responses=[clean_tex]),
            critic_llm_client=FakeLlmClient(
                responses=[CritiqueReport(accepted=True, summary="OK", issues=[])]
            ),
            tex_compiler=FakeTexCompiler(),
        )

        paused = await orchestrator.execute(
            lecture_video_file,
            course_metadata=sample_course_metadata,
            hitl_policy=HitlPolicy(pause_after_preprocessing=True),
        )
        assert paused.status == SessionStatus.HITL_PAUSE
        assert paused.lecture is not None
        assert paused.draft_tex is None

        completed = await orchestrator.resume_session(paused.session_id, approved=True)
        assert completed.status == SessionStatus.COMPLETED
        assert completed.pdf_bytes == MINIMAL_VALID_PDF_BYTES
        assert [ev.to_status for ev in completed.state_history] == [
            SessionStatus.PENDING,
            SessionStatus.PREPROCESSING,
            SessionStatus.HITL_PAUSE,
            SessionStatus.AGENT_LOOP,
            SessionStatus.COMPLETED,
        ]

    @pytest.mark.asyncio
    async def test_langgraph_interrupt_triggers_hitl_pause_and_resumes_from_checkpoint(
        self,
        synthetic_lecture: LectureDTC,
    ) -> None:
        """Checkpointed graph interrupt pauses in HITL_PAUSE and resumes cleanly."""
        from langgraph.graph import END, START, StateGraph

        from nestor.pipeline.conspect.state import ConspectState

        def step_one(state: ConspectState) -> dict[str, object]:
            return {
                "status": ConspectStatus.DRAFTING,
                "draft_tex": r"\documentclass{article}\begin{document}hello\end{document}",
                "execution_trace": ["step_one"],
            }

        def step_two(state: ConspectState) -> dict[str, object]:
            return {
                "status": ConspectStatus.COMPLETED,
                "pdf_bytes": MINIMAL_VALID_PDF_BYTES,
                "execution_trace": ["step_two"],
            }

        builder: StateGraph[ConspectState] = StateGraph(ConspectState)
        builder.add_node("step_one", step_one)
        builder.add_node("step_two", step_two)
        builder.add_edge(START, "step_one")
        builder.add_edge("step_one", "step_two")
        builder.add_edge("step_two", END)
        interrupted_graph = builder.compile(
            checkpointer=create_memory_checkpointer(),
            interrupt_before=["step_two"],
        )

        orchestrator = PipelineOrchestrator(conspect_graph=interrupted_graph)
        dispatched = await orchestrator.dispatch_from_lecture(synthetic_lecture)
        paused = await orchestrator.wait_for_session(dispatched.session_id)

        assert paused.status == SessionStatus.HITL_PAUSE
        assert "step_two" in (paused.hitl_reason or "")
        assert paused.execution_trace == ["step_one"]

        completed = await orchestrator.resume_session(paused.session_id, approved=True)
        assert completed.status == SessionStatus.COMPLETED
        assert completed.pdf_bytes == MINIMAL_VALID_PDF_BYTES
        assert completed.execution_trace == ["step_one", "step_two"]

    @pytest.mark.asyncio
    async def test_orchestrator_interrupt_before_compiler_injects_overrides_and_resumes(
        self,
        sample_course_metadata: CourseMetadata,
    ) -> None:
        """Orchestrator interrupt_before=['compiler'] exposes ambiguous math and injects edits."""
        ambiguous_lecture = LectureDTC(
            course_metadata=sample_course_metadata,
            blocks=[
                DTCBlock(
                    index=0,
                    time_range=TimeRange(start=0.0, end=60.0),
                    board_content=r"\int_0^? e^{-x^2} dx",
                    lector_speech="Интеграл Пуассона.",
                    metadata=DTCBlockMetadata(confidence=0.48, has_formula=True),
                )
            ],
        )
        initial_tex = _valid_tex(sample_course_metadata)
        edited_tex = initial_tex.replace("Poisson Integral", "Verified Gaussian Integral")
        tex_compiler = FakeTexCompiler()

        orchestrator = PipelineOrchestrator(
            llm_client=FakeLlmClient(responses=[initial_tex]),
            critic_llm_client=FakeLlmClient(
                responses=[CritiqueReport(accepted=True, summary="OK", issues=[])]
            ),
            tex_compiler=tex_compiler,
            interrupt_before=[NODE_COMPILER],
        )

        dispatched = await orchestrator.dispatch_from_lecture(ambiguous_lecture)
        paused = await orchestrator.wait_for_session(dispatched.session_id)

        assert paused.status == SessionStatus.HITL_PAUSE
        assert paused.pending_nodes == [NODE_COMPILER]
        assert tex_compiler.call_count == 0

        inspection = await orchestrator.get_checkpoint_inspection(paused.session_id)
        assert inspection.is_interrupted is True
        assert inspection.pending_nodes == (NODE_COMPILER,)
        assert len(inspection.ambiguous_sections) == 1
        assert inspection.ambiguous_sections[0].block_index == 0

        staged = await orchestrator.inject_overrides(
            paused.session_id,
            block_overrides=[
                DTCBlockOverride(
                    block_index=0,
                    board_content=r"\int_0^\infty e^{-x^2} dx = \frac{\sqrt{\pi}}{2}",
                )
            ],
            human_notes="Checked upper bound from video frame.",
        )
        assert staged.status == SessionStatus.HITL_PAUSE
        assert staged.human_notes == "Checked upper bound from video frame."
        assert staged.lecture is not None
        assert staged.lecture.blocks[0].metadata.confidence == 1.0

        completed = await orchestrator.resume_session(
            paused.session_id,
            approved=True,
            edited_tex=edited_tex,
            reason="Manual math inspection approved",
        )
        assert completed.status == SessionStatus.COMPLETED
        assert completed.pending_nodes == []
        assert completed.draft_tex == edited_tex
        assert completed.pdf_bytes == MINIMAL_VALID_PDF_BYTES
        assert tex_compiler.call_count == 1
        assert tex_compiler.last_call is not None
        assert tex_compiler.last_call.source == edited_tex

        post_inspection = await orchestrator.get_checkpoint_inspection(completed.session_id)
        assert post_inspection.ambiguous_sections == []
        assert len(post_inspection.human_overrides) == 2

    @pytest.mark.asyncio
    async def test_dynamic_ambiguous_math_policy_pauses_only_when_low_confidence(
        self,
        sample_course_metadata: CourseMetadata,
    ) -> None:
        """pause_before_compile_on_ambiguous_math triggers compiler interrupt only when needed."""
        low_conf_lecture = LectureDTC(
            course_metadata=sample_course_metadata,
            blocks=[
                DTCBlock(
                    index=0,
                    time_range=TimeRange(start=0.0, end=60.0),
                    board_content=r"\sum_{k=1}^\infty a_k",
                    metadata=DTCBlockMetadata(confidence=0.60, has_formula=True),
                )
            ],
        )
        high_conf_lecture = LectureDTC(
            course_metadata=sample_course_metadata,
            blocks=[
                DTCBlock(
                    index=0,
                    time_range=TimeRange(start=0.0, end=60.0),
                    board_content=r"\sum_{k=1}^\infty a_k",
                    metadata=DTCBlockMetadata(confidence=0.95, has_formula=True),
                )
            ],
        )
        clean_tex = _valid_tex(sample_course_metadata)
        orchestrator = PipelineOrchestrator(
            llm_client=FakeLlmClient(default_response=clean_tex),
            critic_llm_client=FakeLlmClient(
                default_response=CritiqueReport(accepted=True, summary="OK", issues=[])
            ),
            tex_compiler=FakeTexCompiler(),
        )
        policy = HitlPolicy(pause_before_compile_on_ambiguous_math=True)

        dispatched_low = await orchestrator.dispatch_from_lecture(
            low_conf_lecture,
            hitl_policy=policy,
        )
        paused_low = await orchestrator.wait_for_session(dispatched_low.session_id)
        assert paused_low.status == SessionStatus.HITL_PAUSE
        assert paused_low.pending_nodes == [NODE_COMPILER]

        resumed_low = await orchestrator.resume_session(paused_low.session_id, approved=True)
        assert resumed_low.status == SessionStatus.COMPLETED

        dispatched_high = await orchestrator.dispatch_from_lecture(
            high_conf_lecture,
            hitl_policy=policy,
        )
        completed_high = await orchestrator.wait_for_session(dispatched_high.session_id)
        assert completed_high.status == SessionStatus.COMPLETED

    @pytest.mark.asyncio
    async def test_interrupt_after_critic_approve_critique_reroutes_to_compiler(
        self,
        synthetic_lecture: LectureDTC,
    ) -> None:
        """approve_critique=True at post-critic interrupt overrides rejection and compiles."""
        clean_tex = _valid_tex(synthetic_lecture.course_metadata)
        rejected = CritiqueReport(
            accepted=False,
            summary="Unclear notation",
            issues=[
                CritiqueIssue(
                    block_index=0,
                    category="notation",
                    description="Verify constant factor.",
                )
            ],
        )
        tex_compiler = FakeTexCompiler()
        orchestrator = PipelineOrchestrator(
            llm_client=FakeLlmClient(responses=[clean_tex]),
            critic_llm_client=FakeLlmClient(responses=[rejected]),
            tex_compiler=tex_compiler,
            interrupt_after=[NODE_CRITIC],
        )

        dispatched = await orchestrator.dispatch_from_lecture(synthetic_lecture)
        paused = await orchestrator.wait_for_session(dispatched.session_id)
        assert paused.status == SessionStatus.HITL_PAUSE
        assert paused.pending_nodes == [NODE_DRAFTING]

        completed = await orchestrator.resume_session(
            paused.session_id,
            approved=True,
            approve_critique=True,
            human_notes="Factor verified against textbook.",
        )
        assert completed.status == SessionStatus.COMPLETED
        assert completed.pdf_bytes == MINIMAL_VALID_PDF_BYTES
        assert completed.execution_trace == [NODE_DRAFTING, NODE_CRITIC, NODE_COMPILER]
        assert tex_compiler.call_count == 1


class TestConcurrencyCancellationAndShutdown:
    """Verifies concurrency caps, non-destructive wait timeouts, cancel, and shutdown."""

    @pytest.mark.asyncio
    async def test_max_concurrent_tasks_and_shielded_wait_timeout(
        self,
        lecture_video_file: Path,
        sample_course_metadata: CourseMetadata,
    ) -> None:
        """Semaphore serializes concurrent jobs and wait_for_session timeout keeps task alive."""
        active_calls = 0
        peak_active = 0
        release_event = asyncio.Event()

        class SlowAudioProcessor(FakeAudioProcessor):
            async def process_lecture_audio(self, video_path, output_dir, **kwargs):  # type: ignore[override]
                nonlocal active_calls, peak_active
                active_calls += 1
                peak_active = max(peak_active, active_calls)
                try:
                    await release_event.wait()
                    return await super().process_lecture_audio(video_path, output_dir, **kwargs)
                finally:
                    active_calls -= 1

        clean_tex = _valid_tex(sample_course_metadata)
        orchestrator = PipelineOrchestrator(
            preprocessor=_make_preprocessor(audio_processor=SlowAudioProcessor()),
            llm_client=FakeLlmClient(default_response=clean_tex),
            critic_llm_client=FakeLlmClient(
                default_response=CritiqueReport(accepted=True, summary="OK", issues=[])
            ),
            tex_compiler=FakeTexCompiler(),
            max_concurrent_tasks=1,
        )

        s1 = await orchestrator.dispatch(lecture_video_file, course_metadata=sample_course_metadata)
        s2 = await orchestrator.dispatch(lecture_video_file, course_metadata=sample_course_metadata)

        with pytest.raises(asyncio.TimeoutError):
            await orchestrator.wait_for_session(s1.session_id, timeout=0.03)

        assert orchestrator.active_task_count == 2
        assert peak_active == 1

        release_event.set()
        done1, done2 = await asyncio.gather(
            orchestrator.wait_for_session(s1.session_id),
            orchestrator.wait_for_session(s2.session_id),
        )
        assert done1.status == SessionStatus.COMPLETED
        assert done2.status == SessionStatus.COMPLETED
        assert peak_active == 1

    @pytest.mark.asyncio
    async def test_cancel_session_and_shutdown(
        self,
        lecture_video_file: Path,
        sample_course_metadata: CourseMetadata,
    ) -> None:
        """cancel_session marks active task FAILED; terminal sessions cannot be cancelled."""
        started_event = asyncio.Event()
        never_finish = asyncio.Event()

        class BlockingAudioProcessor(FakeAudioProcessor):
            async def process_lecture_audio(self, video_path, output_dir, **kwargs):  # type: ignore[override]
                started_event.set()
                await never_finish.wait()
                return await super().process_lecture_audio(video_path, output_dir, **kwargs)

        orchestrator = PipelineOrchestrator(
            preprocessor=_make_preprocessor(audio_processor=BlockingAudioProcessor()),
        )

        s1 = await orchestrator.dispatch(lecture_video_file, course_metadata=sample_course_metadata)
        await started_event.wait()

        cancelled = await orchestrator.cancel_session(s1.session_id, reason="User aborted")
        assert cancelled.status == SessionStatus.FAILED

        with pytest.raises(InvalidStateTransitionError):
            await orchestrator.cancel_session(s1.session_id)

        s2 = await orchestrator.dispatch(lecture_video_file, course_metadata=sample_course_metadata)
        await asyncio.sleep(0.01)
        await orchestrator.shutdown(cancel_active=True, timeout=2.0)

        s2_after = await orchestrator.get_session(s2.session_id)
        assert s2_after.status == SessionStatus.FAILED
        assert orchestrator.active_task_count == 0

    @pytest.mark.asyncio
    async def test_delete_completed_session_and_upload_cleanup(
        self,
        tmp_path: Path,
        lecture_video_file: Path,
        sample_course_metadata: CourseMetadata,
    ) -> None:
        """delete_session removes session, cleans managed uploads, and preserves external files."""
        upload_dir = tmp_path / "uploads"
        session_dir = upload_dir / "managed-session_abc123"
        session_dir.mkdir(parents=True)
        managed_video = session_dir / "lecture.mp4"
        managed_video.write_bytes(b"managed-video-bytes")

        clean_tex = _valid_tex(sample_course_metadata)
        approved_report = CritiqueReport(accepted=True, summary="Verified", issues=[])
        orchestrator = PipelineOrchestrator(
            preprocessor=_make_preprocessor(),
            llm_client=FakeLlmClient(responses=[clean_tex, clean_tex]),
            critic_llm_client=FakeLlmClient(responses=[approved_report, approved_report]),
            tex_compiler=FakeTexCompiler(),
        )

        # Managed upload inside upload_dir is removed upon deletion.
        managed = await orchestrator.execute(
            managed_video,
            course_metadata=sample_course_metadata,
            session_id="managed-session",
        )
        assert managed.status == SessionStatus.COMPLETED
        await orchestrator.delete_session(managed.session_id, upload_dir=upload_dir)

        assert not managed_video.exists()
        assert not session_dir.exists()
        with pytest.raises(SessionNotFoundError):
            await orchestrator.get_session(managed.session_id)

        # External file outside upload_dir is preserved upon deletion.
        external = await orchestrator.execute(
            lecture_video_file,
            course_metadata=sample_course_metadata,
            session_id="external-session",
        )
        assert external.status == SessionStatus.COMPLETED
        await orchestrator.delete_session(external.session_id, upload_dir=upload_dir)
        assert lecture_video_file.exists()

        with pytest.raises(SessionNotFoundError):
            await orchestrator.delete_session("does-not-exist", upload_dir=upload_dir)

    @pytest.mark.asyncio
    async def test_delete_active_session_cancels_task_without_race(
        self,
        tmp_path: Path,
        sample_course_metadata: CourseMetadata,
    ) -> None:
        """delete_session cancels and awaits an active task before deleting from store."""
        started_event = asyncio.Event()
        never_finish = asyncio.Event()

        class BlockingAudioProcessor(FakeAudioProcessor):
            async def process_lecture_audio(self, video_path, output_dir, **kwargs):  # type: ignore[override]
                started_event.set()
                await never_finish.wait()
                return await super().process_lecture_audio(video_path, output_dir, **kwargs)

        upload_dir = tmp_path / "uploads"
        session_dir = upload_dir / "active-session_123456"
        session_dir.mkdir(parents=True)
        video_file = session_dir / "lecture.mp4"
        video_file.write_bytes(b"active-video")

        orchestrator = PipelineOrchestrator(
            preprocessor=_make_preprocessor(audio_processor=BlockingAudioProcessor()),
        )

        session = await orchestrator.dispatch(
            video_file,
            course_metadata=sample_course_metadata,
            session_id="active-session",
        )
        await started_event.wait()
        assert orchestrator.active_task_count == 1

        await orchestrator.delete_session(session.session_id, upload_dir=upload_dir)

        assert orchestrator.active_task_count == 0
        assert not video_file.exists()
        assert not session_dir.exists()
        with pytest.raises(SessionNotFoundError):
            await orchestrator.get_session(session.session_id)


class TestCompletedPdfInvariant:
    """Verifies that COMPLETED sessions always persist non-empty pdf_bytes before notification."""

    @pytest.mark.asyncio
    async def test_refuses_completed_when_compiler_returns_empty_pdf(
        self,
        synthetic_lecture: LectureDTC,
    ) -> None:
        """A compiler reporting success with empty pdf_bytes must transition to FAILED."""

        class EmptyPdfCompiler(FakeTexCompiler):
            async def compile(self, tex_source, *, output_filename="document.pdf", timeout=None):
                return CompilationResult(
                    success=True,
                    pdf_bytes=b"",
                    errors=[],
                    log="Empty output",
                    output_filename=output_filename,
                )

        clean_tex = _valid_tex(synthetic_lecture.course_metadata)
        orchestrator = PipelineOrchestrator(
            llm_client=FakeLlmClient(default_response=clean_tex),
            critic_llm_client=FakeLlmClient(
                default_response=CritiqueReport(accepted=True, summary="OK", issues=[])
            ),
            tex_compiler=EmptyPdfCompiler(),
        )

        dispatched = await orchestrator.dispatch_from_lecture(synthetic_lecture)
        result = await orchestrator.wait_for_session(dispatched.session_id)

        assert result.status == SessionStatus.FAILED
        assert result.pdf_bytes is None
        assert result.error_message is not None

    @pytest.mark.asyncio
    async def test_transition_invariant_blocks_completed_without_pdf_bytes(
        self,
        synthetic_lecture: LectureDTC,
    ) -> None:
        """_transition never transitions to COMPLETED when pdf_bytes is None or empty."""
        orchestrator = PipelineOrchestrator()
        session = await orchestrator.session_manager.create_session(
            lecture=synthetic_lecture,
        )
        await orchestrator.session_manager.transition(
            session.session_id,
            SessionStatus.PREPROCESSING,
        )
        await orchestrator.session_manager.transition(
            session.session_id,
            SessionStatus.AGENT_LOOP,
        )

        result = await orchestrator._transition(
            session.session_id,
            SessionStatus.COMPLETED,
            pdf_bytes=b"",
        )

        assert result.status == SessionStatus.FAILED
        assert result.pdf_bytes is None
        assert result.error_message is not None

    @pytest.mark.asyncio
    async def test_pdf_bytes_persisted_before_completed_event_emitted(
        self,
        synthetic_lecture: LectureDTC,
    ) -> None:
        """pdf_bytes is already committed in session_manager when COMPLETED event fires."""
        observed_persisted_pdfs: list[bytes | None] = []

        class VerifyingObserver:
            async def on_session_transition(self, session, event) -> None:
                if session.status == SessionStatus.COMPLETED:
                    stored = await orchestrator.session_manager.get_session(session.session_id)
                    observed_persisted_pdfs.append(stored.pdf_bytes)

            async def on_graph_node_update(
                self, session_id, thread_id, node_name, state_update
            ) -> None:
                return None

            async def on_stage_progress(
                self,
                session_id,
                stage,
                progress,
                detail=None,
                *,
                batch_index=None,
                total_batches=None,
            ) -> None:
                return None

        clean_tex = _valid_tex(synthetic_lecture.course_metadata)
        orchestrator = PipelineOrchestrator(
            llm_client=FakeLlmClient(default_response=clean_tex),
            critic_llm_client=FakeLlmClient(
                default_response=CritiqueReport(accepted=True, summary="OK", issues=[])
            ),
            tex_compiler=FakeTexCompiler(),
            event_observer=VerifyingObserver(),
        )

        dispatched = await orchestrator.dispatch_from_lecture(synthetic_lecture)
        completed = await orchestrator.wait_for_session(dispatched.session_id)

        assert completed.status == SessionStatus.COMPLETED
        assert observed_persisted_pdfs == [MINIMAL_VALID_PDF_BYTES]
