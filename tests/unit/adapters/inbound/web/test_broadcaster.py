"""Unit tests for EventBroadcaster translation, pub/sub fan-out, and observer isolation."""

import pytest

from nestor.adapters.inbound.web.broadcaster import EventBroadcaster
from nestor.adapters.inbound.web.schemas import (
    AgentStateEvent,
    CompilerLogEvent,
    DraftLatexSnapshotEvent,
    SessionStatusEvent,
    StageProgressEvent,
)
from nestor.adapters.outbound.compiler.fake import FakeTexCompiler
from nestor.adapters.outbound.llm.fake import FakeLlmClient
from nestor.domain.contracts.dtc import LectureDTC
from nestor.pipeline.conspect.nodes.drafting import build_canonical_preamble
from nestor.pipeline.conspect.state import (
    ConspectStatus,
    CritiqueIssue,
    CritiqueReport,
    CritiqueSeverity,
)
from nestor.pipeline.orchestrator import PipelineOrchestrator
from nestor.pipeline.session import SessionStatus
from nestor.ports.compiler import CompilationResult, LatexError, LatexErrorKind


class TestEventBroadcasterTranslation:
    """Verifies translation of LangGraph node updates into typed WebSocket events."""

    def test_constructor_validates_bounds(self) -> None:
        """Reject non-positive queue size and negative history limit."""
        with pytest.raises(ValueError, match="max_queue_size"):
            EventBroadcaster(max_queue_size=0)
        with pytest.raises(ValueError, match="history_limit"):
            EventBroadcaster(history_limit=-1)

    def test_translate_drafting_and_patching_emit_snapshot(self) -> None:
        """Drafting and patching node updates emit AgentStateEvent and DraftLatexSnapshotEvent."""
        broadcaster = EventBroadcaster()
        tex = "\\documentclass{article}\n\\begin{document}\nHi\n\\end{document}\n"

        events = broadcaster.translate_node_update(
            session_id="s-1",
            thread_id="t-1",
            node_name="drafting",
            state_update={
                "status": ConspectStatus.DRAFTING,
                "draft_tex": tex,
                "draft_attempts": 1,
                "execution_trace": ["drafting"],
            },
        )

        assert len(events) == 2
        agent_ev, snap_ev = events
        assert isinstance(agent_ev, AgentStateEvent)
        assert agent_ev.node == "drafting"
        assert agent_ev.conspect_status == ConspectStatus.DRAFTING
        assert agent_ev.draft_attempts == 1
        assert agent_ev.execution_trace == ["drafting"]

        assert isinstance(snap_ev, DraftLatexSnapshotEvent)
        assert snap_ev.node == "drafting"
        assert snap_ev.draft_tex == tex
        assert snap_ev.line_count == 4
        assert snap_ev.draft_attempts == 1

    def test_translate_critic_extracts_report_summary(self) -> None:
        """Critic node updates populate critique acceptance, summary, and issue count."""
        broadcaster = EventBroadcaster()
        report = CritiqueReport(
            accepted=False,
            summary="Missing continuity hypothesis",
            issues=[
                CritiqueIssue(
                    severity=CritiqueSeverity.ERROR,
                    category="hypothesis",
                    description="f must be continuous on [a, b].",
                )
            ],
        )

        events = broadcaster.translate_node_update(
            session_id="s-1",
            thread_id="t-1",
            node_name="critic",
            state_update={
                "status": ConspectStatus.CRITIQUING,
                "critique": report,
                "execution_trace": ["critic"],
            },
        )

        assert len(events) == 1
        agent_ev = events[0]
        assert isinstance(agent_ev, AgentStateEvent)
        assert agent_ev.critique_accepted is False
        assert agent_ev.critique_summary == "Missing continuity hypothesis"
        assert agent_ev.critique_issues_count == 1

    def test_translate_compiler_emits_compiler_log_event(self) -> None:
        """Compiler node updates emit AgentStateEvent and CompilerLogEvent with diagnostics."""
        broadcaster = EventBroadcaster()
        err = LatexError(
            message="Undefined control sequence.",
            line=12,
            kind=LatexErrorKind.UNDEFINED_CONTROL_SEQUENCE,
            context=r"\badcmd",
        )
        result = CompilationResult(
            success=False,
            pdf_bytes=None,
            errors=[err],
            log="! Undefined control sequence.\nl.12 \\badcmd",
            output_filename="lecture.pdf",
        )

        events = broadcaster.translate_node_update(
            session_id="s-1",
            thread_id="t-1",
            node_name="compiler",
            state_update={
                "status": ConspectStatus.COMPILING,
                "compilation_result": result,
                "compiler_errors": [err],
                "execution_trace": ["compiler"],
            },
        )

        assert len(events) == 2
        agent_ev, log_ev = events
        assert isinstance(agent_ev, AgentStateEvent)
        assert agent_ev.conspect_status == ConspectStatus.COMPILING

        assert isinstance(log_ev, CompilerLogEvent)
        assert log_ev.success is False
        assert "Undefined control sequence" in log_ev.log
        assert log_ev.errors == [err]
        assert log_ev.output_filename == "lecture.pdf"


class TestEventBroadcasterPubSub:
    """Verifies subscriber isolation, replay buffer, and bounded queue backpressure."""

    @pytest.mark.asyncio
    async def test_fanout_isolation_and_replay_control(self) -> None:
        """Multiple subscribers on same session receive events; other sessions remain isolated."""
        broadcaster = EventBroadcaster()
        await broadcaster.on_graph_node_update(
            "s-1",
            "t-1",
            "drafting",
            {"status": ConspectStatus.DRAFTING, "draft_tex": "v1", "draft_attempts": 1},
        )

        async with (
            broadcaster.subscribe("s-1", replay=True) as (buf1, q1),
            broadcaster.subscribe("s-1", replay=False) as (buf2, q2),
            broadcaster.subscribe("s-2", replay=True) as (buf_other, q_other),
        ):
            assert broadcaster.subscriber_count("s-1") == 2
            assert broadcaster.subscriber_count("s-2") == 1
            assert broadcaster.subscriber_count() == 3
            assert len(buf1) == 2
            assert buf2 == []
            assert buf_other == []

            await broadcaster.on_graph_node_update(
                "s-1",
                "t-1",
                "patching",
                {"status": ConspectStatus.PATCHING, "draft_tex": "v2", "patch_attempts": 1},
            )

            ev1_a = q1.get_nowait()
            ev1_b = q1.get_nowait()
            ev2_a = q2.get_nowait()
            ev2_b = q2.get_nowait()
            assert isinstance(ev1_a, AgentStateEvent)
            assert isinstance(ev1_b, DraftLatexSnapshotEvent)
            assert ev1_b.draft_tex == "v2"
            assert isinstance(ev2_a, AgentStateEvent)
            assert isinstance(ev2_b, DraftLatexSnapshotEvent)
            assert q_other.empty()

        assert broadcaster.subscriber_count() == 0
        await broadcaster.clear_session("s-1")
        async with broadcaster.subscribe("s-1", replay=True) as (buf_after_clear, _):
            assert buf_after_clear == []

    @pytest.mark.asyncio
    async def test_slow_subscriber_drops_oldest_event(self) -> None:
        """Full bounded subscriber queues drop oldest events and retain newest."""
        broadcaster = EventBroadcaster(max_queue_size=2, history_limit=0)

        async with broadcaster.subscribe("s-slow") as (_, queue):
            for idx in range(4):
                await broadcaster.on_graph_node_update(
                    "s-slow",
                    "t-slow",
                    f"node_{idx}",
                    {"status": ConspectStatus.DRAFTING},
                )

            first = queue.get_nowait()
            second = queue.get_nowait()
            assert isinstance(first, AgentStateEvent)
            assert isinstance(second, AgentStateEvent)
            assert [first.node, second.node] == ["node_2", "node_3"]


class TestOrchestratorObserverIsolation:
    """Verifies orchestrator isolates observer failures during live streaming."""

    @pytest.mark.asyncio
    async def test_failing_observer_does_not_abort_pipeline(
        self,
        synthetic_lecture: LectureDTC,
    ) -> None:
        """Exceptions raised by an observer are logged and do not fail the session."""

        class BrokenObserver:
            async def on_session_transition(self, session, event) -> None:
                raise RuntimeError("observer transition boom")

            async def on_graph_node_update(
                self, session_id, thread_id, node_name, state_update
            ) -> None:
                raise RuntimeError("observer node boom")

        broadcaster = EventBroadcaster()
        preamble = build_canonical_preamble(synthetic_lecture.course_metadata)
        clean_tex = f"{preamble}\n\\begin{{document}}\n$x^2$\n\\end{{document}}\n"

        orchestrator = PipelineOrchestrator(
            llm_client=FakeLlmClient(responses=[clean_tex]),
            critic_llm_client=FakeLlmClient(
                responses=[CritiqueReport(accepted=True, summary="OK", issues=[])]
            ),
            tex_compiler=FakeTexCompiler(),
            event_observer=BrokenObserver(),
        )
        orchestrator.add_observer(broadcaster)

        dispatched = await orchestrator.dispatch_from_lecture(synthetic_lecture)
        completed = await orchestrator.wait_for_session(dispatched.session_id)

        assert completed.status == SessionStatus.COMPLETED
        async with broadcaster.subscribe(dispatched.session_id, replay=True) as (buffered, _):
            assert any(isinstance(ev, SessionStatusEvent) for ev in buffered)
            assert any(isinstance(ev, DraftLatexSnapshotEvent) for ev in buffered)
            assert any(isinstance(ev, CompilerLogEvent) for ev in buffered)

    @pytest.mark.asyncio
    async def test_stage_progress_and_node_step_progress_events(self) -> None:
        """Broadcaster emits StageProgressEvent and computes step_progress on AgentStateEvent."""
        broadcaster = EventBroadcaster()

        await broadcaster.on_stage_progress(
            "sess-prog",
            "preprocessing",
            58,
            "Batch 2/4 extracted",
            batch_index=2,
            total_batches=4,
        )
        await broadcaster.on_graph_node_update(
            "sess-prog",
            "thread-prog",
            "patching",
            {
                "status": ConspectStatus.PATCHING,
                "patch_attempts": 2,
                "max_patch_attempts": 3,
                "execution_trace": ["drafting", "critic", "compiler", "patching"],
            },
        )

        async with broadcaster.subscribe("sess-prog", replay=True) as (buffered, _):
            assert len(buffered) == 2
            stage_ev, agent_ev = buffered
            assert isinstance(stage_ev, StageProgressEvent)
            assert stage_ev.stage == "preprocessing"
            assert stage_ev.step_progress == 58
            assert stage_ev.batch_index == 2
            assert stage_ev.total_batches == 4
            assert stage_ev.detail == "Batch 2/4 extracted"

            assert isinstance(agent_ev, AgentStateEvent)
            assert agent_ev.step_progress == 60
            assert agent_ev.progress_detail == "Patch 2/3"
            assert agent_ev.max_patch_attempts == 3
