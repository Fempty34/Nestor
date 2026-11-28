"""Integration tests for the /ws/sessions/{session_id} WebSocket streaming endpoint."""

import asyncio
from typing import Any

from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from nestor.adapters.inbound.web import Environment, EventBroadcaster, WebServerSettings, create_app
from nestor.adapters.outbound.compiler.fake import MINIMAL_VALID_PDF_BYTES, FakeTexCompiler
from nestor.adapters.outbound.llm.fake import FakeLlmClient
from nestor.domain.contracts.dtc import LectureDTC
from nestor.pipeline.conspect.nodes.drafting import build_canonical_preamble
from nestor.pipeline.conspect.state import (
    CritiqueIssue,
    CritiqueReport,
    CritiqueSeverity,
)
from nestor.pipeline.orchestrator import HitlPolicy, PipelineOrchestrator
from nestor.pipeline.session import SessionStatus
from nestor.ports.compiler import CompilationResult, LatexErrorKind


def _make_ws_client(
    *,
    orchestrator: PipelineOrchestrator | None = None,
    broadcaster: EventBroadcaster | None = None,
) -> TestClient:
    settings = WebServerSettings(
        _env_file=None,  # type: ignore[call-arg]
        environment=Environment.TEST,
        cors_allow_origins=["https://ui.nestor.local"],
    )
    app = create_app(
        settings=settings,
        orchestrator=orchestrator,
        broadcaster=broadcaster,
    )
    return TestClient(app)


def _receive_until_close(ws: Any) -> tuple[list[dict[str, Any]], int]:
    """Read JSON frames from a WebSocket until the server closes the connection."""
    events: list[dict[str, Any]] = []
    close_code = 1000
    while True:
        try:
            events.append(ws.receive_json())
        except WebSocketDisconnect as exc:
            close_code = exc.code
            break
    return events, close_code


class TestWebSocketSessionStream:
    """Verifies WebSocket streaming of agent states, compiler logs, and LaTeX drafts."""

    def test_unknown_session_emits_error_and_closes_4404(self) -> None:
        """Connecting to a nonexistent session returns error frame and closes with 4404."""
        with (
            _make_ws_client() as client,
            client.websocket_connect("/ws/sessions/does-not-exist") as ws,
        ):
            events, close_code = _receive_until_close(ws)

        assert close_code == 4404
        assert len(events) == 1
        assert events[0]["type"] == "error"
        assert events[0]["code"] == "session_not_found"
        assert events[0]["session_id"] == "does-not-exist"

    def test_streams_agent_states_draft_snapshots_and_compiler_logs_live(
        self,
        synthetic_lecture: LectureDTC,
    ) -> None:
        """Streams full drafting->critic->compiler->patching->compiler lifecycle live."""
        preamble = build_canonical_preamble(synthetic_lecture.course_metadata)
        draft_v1 = f"{preamble}\n\\begin{{document}}\nDraft v1\n\\end{{document}}\n"
        draft_v2 = f"{preamble}\n\\begin{{document}}\nDraft v2 \\badcmd\n\\end{{document}}\n"
        patched_tex = f"{preamble}\n\\begin{{document}}\nDraft v2 fixed\n\\end{{document}}\n"

        drafting_llm = FakeLlmClient(responses=[draft_v1, draft_v2])
        critic_llm = FakeLlmClient(
            responses=[
                CritiqueReport(
                    accepted=False,
                    summary="Needs tighter proof",
                    issues=[
                        CritiqueIssue(
                            severity=CritiqueSeverity.ERROR,
                            category="proof",
                            description="Expand squeeze theorem step.",
                        )
                    ],
                ),
                CritiqueReport(accepted=True, summary="Mathematically sound", issues=[]),
            ]
        )
        patcher_llm = FakeLlmClient(responses=[patched_tex])
        tex_compiler = FakeTexCompiler(
            default_result=CompilationResult(
                success=True,
                pdf_bytes=MINIMAL_VALID_PDF_BYTES,
                errors=[],
                log="Compiled document.pdf cleanly.",
            )
        )
        tex_compiler.enqueue_syntax_error(
            message="Undefined control sequence.",
            line=15,
            kind=LatexErrorKind.UNDEFINED_CONTROL_SEQUENCE,
            context=r"\badcmd",
        )

        orchestrator = PipelineOrchestrator(
            llm_client=drafting_llm,
            critic_llm_client=critic_llm,
            patcher_llm_client=patcher_llm,
            tex_compiler=tex_compiler,
        )

        with _make_ws_client(orchestrator=orchestrator) as client:
            session = asyncio.run(
                orchestrator.session_manager.create_session(
                    session_id="ws-live-1",
                    lecture=synthetic_lecture,
                )
            )
            with client.websocket_connect(f"/ws/sessions/{session.session_id}") as ws:
                initial = ws.receive_json()
                assert initial["type"] == "session_status"
                assert initial["status"] == "pending"

                # Trigger graph execution while WebSocket client is connected.
                async def _run_pipeline() -> None:
                    await orchestrator._transition(
                        session.session_id,
                        SessionStatus.AGENT_LOOP,
                        reason="Starting live test run",
                    )
                    await orchestrator._run_conspect_stage(
                        session_id=session.session_id,
                        thread_id=session.thread_id,
                        lecture=synthetic_lecture,
                        policy=HitlPolicy(),
                        graph_input={
                            "lecture": synthetic_lecture,
                            "draft_tex": "",
                            "draft_attempts": 0,
                            "max_draft_attempts": 3,
                            "patch_attempts": 0,
                            "max_patch_attempts": 3,
                            "execution_trace": [],
                            "critique_history": [],
                            "compiler_errors": [],
                        },
                    )

                # Run via TestClient portal so it executes on the ASGI event loop.
                portal = client.portal
                assert portal is not None
                portal.call(_run_pipeline)

                events, close_code = _receive_until_close(ws)

        assert close_code == 1000

        agent_nodes = [ev["node"] for ev in events if ev["type"] == "agent_state"]
        assert agent_nodes == [
            "drafting",
            "critic",
            "drafting",
            "critic",
            "compiler",
            "patching",
            "compiler",
        ]

        snapshots = [ev for ev in events if ev["type"] == "draft_latex_snapshot"]
        assert [(s["node"], s["draft_tex"]) for s in snapshots] == [
            ("drafting", draft_v1),
            ("drafting", draft_v2),
            ("patching", patched_tex),
        ]

        compiler_logs = [ev for ev in events if ev["type"] == "compiler_log"]
        assert len(compiler_logs) == 2
        assert compiler_logs[0]["success"] is False
        assert compiler_logs[0]["errors"][0]["kind"] == "undefined_control_sequence"
        assert compiler_logs[1]["success"] is True
        assert "Compiled document.pdf cleanly." in compiler_logs[1]["log"]

        statuses = [ev for ev in events if ev["type"] == "session_status"]
        assert [s["status"] for s in statuses] == ["agent_loop", "completed"]
        assert statuses[-1]["has_pdf"] is True

    def test_late_subscriber_receives_buffered_replay_and_closes(
        self,
        synthetic_lecture: LectureDTC,
    ) -> None:
        """Client connecting after fast dispatch completes still receives full event replay."""
        preamble = build_canonical_preamble(synthetic_lecture.course_metadata)
        clean_tex = f"{preamble}\n\\begin{{document}}\n$e^{{i\\pi}}+1=0$\n\\end{{document}}\n"

        orchestrator = PipelineOrchestrator(
            llm_client=FakeLlmClient(responses=[clean_tex]),
            critic_llm_client=FakeLlmClient(
                responses=[CritiqueReport(accepted=True, summary="Verified", issues=[])]
            ),
            tex_compiler=FakeTexCompiler(
                default_result=CompilationResult(
                    success=True,
                    pdf_bytes=MINIMAL_VALID_PDF_BYTES,
                    errors=[],
                    log="Tectonic OK",
                )
            ),
        )

        with _make_ws_client(orchestrator=orchestrator) as client:
            portal = client.portal
            assert portal is not None

            async def _dispatch_and_wait() -> str:
                sess = await orchestrator.dispatch_from_lecture(
                    synthetic_lecture,
                    session_id="ws-replay-1",
                )
                await orchestrator.wait_for_session(sess.session_id)
                return sess.session_id

            session_id = portal.call(_dispatch_and_wait)

            with client.websocket_connect(f"/ws/sessions/{session_id}") as ws:
                events, close_code = _receive_until_close(ws)

        assert close_code == 1000
        types = [ev["type"] for ev in events]
        assert "session_status" in types
        assert "agent_state" in types
        assert "draft_latex_snapshot" in types
        assert "compiler_log" in types
        assert events[-1]["type"] == "session_status"
        assert events[-1]["status"] == "completed"

    def test_hitl_pause_keeps_socket_open_and_streams_recompiled_edit(
        self,
        synthetic_lecture: LectureDTC,
    ) -> None:
        """WebSocket stays open across HITL_PAUSE and streams hitl_compile updates on resume."""
        preamble = build_canonical_preamble(synthetic_lecture.course_metadata)
        initial_tex = f"{preamble}\n\\begin{{document}}\nInitial\n\\end{{document}}\n"
        edited_tex = f"{preamble}\n\\begin{{document}}\nEdited by human\n\\end{{document}}\n"

        orchestrator = PipelineOrchestrator(
            llm_client=FakeLlmClient(responses=[initial_tex]),
            critic_llm_client=FakeLlmClient(
                responses=[CritiqueReport(accepted=True, summary="OK", issues=[])]
            ),
            tex_compiler=FakeTexCompiler(
                default_result=CompilationResult(
                    success=True,
                    pdf_bytes=MINIMAL_VALID_PDF_BYTES,
                    errors=[],
                    log="Recompiled cleanly",
                )
            ),
            default_hitl_policy=HitlPolicy(pause_before_completion=True),
        )

        with _make_ws_client(orchestrator=orchestrator) as client:
            portal = client.portal
            assert portal is not None

            async def _run_until_hitl() -> str:
                sess = await orchestrator.dispatch_from_lecture(
                    synthetic_lecture,
                    session_id="ws-hitl-1",
                )
                paused = await orchestrator.wait_for_session(sess.session_id)
                assert paused.status.value == "hitl_pause"
                return paused.session_id

            session_id = portal.call(_run_until_hitl)

            with client.websocket_connect(f"/ws/sessions/{session_id}") as ws:
                # Drain replay up to HITL_PAUSE; socket remains open!
                paused_events: list[dict[str, Any]] = []
                while True:
                    ev = ws.receive_json()
                    paused_events.append(ev)
                    if ev["type"] == "session_status" and ev["status"] == "hitl_pause":
                        break

                # Verify ping/pong works while waiting in HITL_PAUSE.
                ws.send_text('{"type": "ping"}')
                pong = ws.receive_json()
                assert pong["type"] == "pong"

                # Resume with edited LaTeX and verify live hitl_compile stream + clean close.
                portal.call(
                    lambda: orchestrator.resume_session(
                        session_id,
                        approved=True,
                        edited_tex=edited_tex,
                    )
                )
                resumed_events, close_code = _receive_until_close(ws)

        assert close_code == 1000
        assert any(
            ev["type"] == "draft_latex_snapshot"
            and ev["node"] == "hitl_compile"
            and ev["draft_tex"] == edited_tex
            for ev in resumed_events
        )
        assert any(
            ev["type"] == "compiler_log"
            and ev["node"] == "hitl_compile"
            and ev["success"] is True
            and "Recompiled cleanly" in ev["log"]
            for ev in resumed_events
        )
        assert resumed_events[-1]["type"] == "session_status"
        assert resumed_events[-1]["status"] == "completed"
        assert len(paused_events) >= 4
