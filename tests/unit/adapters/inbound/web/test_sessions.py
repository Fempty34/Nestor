"""Integration tests for HTTP session inspection and HITL override endpoints."""

from fastapi.testclient import TestClient

from nestor.adapters.inbound.web import Environment, WebServerSettings, create_app
from nestor.adapters.outbound.compiler.fake import MINIMAL_VALID_PDF_BYTES, FakeTexCompiler
from nestor.adapters.outbound.llm.fake import FakeLlmClient
from nestor.domain.contracts.dtc import (
    CourseMetadata,
    DTCBlock,
    DTCBlockMetadata,
    LectureDTC,
    TimeRange,
)
from nestor.pipeline.conspect.graph import NODE_COMPILER, NODE_CRITIC
from nestor.pipeline.conspect.nodes.drafting import build_canonical_preamble
from nestor.pipeline.conspect.state import (
    CritiqueIssue,
    CritiqueReport,
    CritiqueSeverity,
)
from nestor.pipeline.orchestrator import PipelineOrchestrator


def _make_client(orchestrator: PipelineOrchestrator) -> TestClient:
    settings = WebServerSettings(
        _env_file=None,  # type: ignore[call-arg]
        environment=Environment.TEST,
        cors_allow_origins=["https://ui.nestor.local"],
    )
    app = create_app(settings=settings, orchestrator=orchestrator)
    return TestClient(app)


def _ambiguous_lecture(metadata: CourseMetadata) -> LectureDTC:
    return LectureDTC(
        course_metadata=metadata,
        blocks=[
            DTCBlock(
                index=0,
                time_range=TimeRange(start=0.0, end=45.0),
                board_content=r"\int_0^? e^{-x^2} dx",
                lector_speech="Poisson integral.",
                metadata=DTCBlockMetadata(confidence=0.45, has_formula=True),
            ),
            DTCBlock(
                index=1,
                time_range=TimeRange(start=45.0, end=90.0),
                board_content=r"\Gamma(1/2) = \sqrt{\pi}",
                lector_speech="Gamma function value.",
                metadata=DTCBlockMetadata(confidence=0.95, has_formula=True),
            ),
        ],
    )


class TestSessionsHttpEndpoints:
    """Verifies GET /sessions, GET /sessions/{id}, and POST /sessions/{id}/overrides."""

    def test_inspect_paused_session_and_submit_overrides_with_resume(
        self,
        sample_course_metadata: CourseMetadata,
    ) -> None:
        """Inspects interrupted session, stages edits, then submits override + resume to PDF."""
        lecture = _ambiguous_lecture(sample_course_metadata)
        preamble = build_canonical_preamble(sample_course_metadata)
        initial_tex = f"{preamble}\n\\begin{{document}}\nDraft math\n\\end{{document}}\n"
        edited_tex = f"{preamble}\n\\begin{{document}}\nHuman verified math\n\\end{{document}}\n"
        tex_compiler = FakeTexCompiler()

        orchestrator = PipelineOrchestrator(
            llm_client=FakeLlmClient(responses=[initial_tex]),
            critic_llm_client=FakeLlmClient(
                responses=[CritiqueReport(accepted=True, summary="OK", issues=[])]
            ),
            tex_compiler=tex_compiler,
            interrupt_before=[NODE_COMPILER],
        )

        with _make_client(orchestrator) as client:
            portal = client.portal
            assert portal is not None

            async def _run_until_pause() -> str:
                sess = await orchestrator.dispatch_from_lecture(
                    lecture,
                    session_id="http-hitl-1",
                )
                await orchestrator.wait_for_session(sess.session_id)
                return sess.session_id

            session_id = portal.call(_run_until_pause)

            list_resp = client.get("/sessions", params={"status": "hitl_pause"})
            assert list_resp.status_code == 200
            assert [item["session_id"] for item in list_resp.json()] == [session_id]

            detail_resp = client.get(f"/sessions/{session_id}")
            assert detail_resp.status_code == 200
            detail = detail_resp.json()
            assert detail["status"] == "hitl_pause"
            assert detail["is_interrupted"] is True
            assert detail["pending_nodes"] == [NODE_COMPILER]
            assert detail["draft_tex"] == initial_tex
            assert len(detail["ambiguous_sections"]) == 1
            assert detail["ambiguous_sections"][0]["block_index"] == 0
            assert tex_compiler.call_count == 0

            # Stage DTC block override without resuming yet.
            stage_resp = client.post(
                f"/sessions/{session_id}/overrides",
                json={
                    "resume": False,
                    "block_overrides": [
                        {
                            "block_index": 0,
                            "board_content": r"\int_0^\infty e^{-x^2} dx = \frac{\sqrt{\pi}}{2}",
                        }
                    ],
                    "human_notes": "Confirmed upper bound from frame.",
                },
            )
            assert stage_resp.status_code == 200
            staged = stage_resp.json()
            assert staged["status"] == "hitl_pause"
            assert staged["ambiguous_sections"] == []
            assert staged["human_notes"] == "Confirmed upper bound from frame."
            assert len(staged["human_overrides"]) == 1

            # Submit final LaTeX edit and resume graph execution.
            resume_resp = client.post(
                f"/sessions/{session_id}/overrides",
                json={
                    "approved": True,
                    "resume": True,
                    "edited_tex": edited_tex,
                    "reason": "Human math check passed",
                },
            )
            assert resume_resp.status_code == 200
            completed = resume_resp.json()
            assert completed["status"] == "completed"
            assert completed["is_interrupted"] is False
            assert completed["pending_nodes"] == []
            assert completed["draft_tex"] == edited_tex
            assert completed["has_pdf"] is True
            assert len(completed["human_overrides"]) == 2
            assert tex_compiler.call_count == 1
            assert tex_compiler.last_call is not None
            assert tex_compiler.last_call.source == edited_tex

            final_session = portal.call(lambda: orchestrator.get_session(session_id))
            assert final_session.pdf_bytes == MINIMAL_VALID_PDF_BYTES

    def test_post_overrides_approve_critique_after_critic_interrupt(
        self,
        synthetic_lecture: LectureDTC,
    ) -> None:
        """POST /sessions/{id}/overrides with approve_critique=True compiles after critic."""
        preamble = build_canonical_preamble(synthetic_lecture.course_metadata)
        clean_tex = f"{preamble}\n\\begin{{document}}\nProof OK\n\\end{{document}}\n"
        rejected = CritiqueReport(
            accepted=False,
            summary="Needs review",
            issues=[
                CritiqueIssue(
                    block_index=0,
                    severity=CritiqueSeverity.ERROR,
                    category="formula",
                    description="Check sign.",
                )
            ],
        )
        orchestrator = PipelineOrchestrator(
            llm_client=FakeLlmClient(responses=[clean_tex]),
            critic_llm_client=FakeLlmClient(responses=[rejected]),
            tex_compiler=FakeTexCompiler(),
            interrupt_after=[NODE_CRITIC],
        )

        with _make_client(orchestrator) as client:
            portal = client.portal
            assert portal is not None

            async def _dispatch() -> str:
                sess = await orchestrator.dispatch_from_lecture(
                    synthetic_lecture,
                    session_id="http-critic-override",
                )
                await orchestrator.wait_for_session(sess.session_id)
                return sess.session_id

            session_id = portal.call(_dispatch)
            resp = client.post(
                f"/sessions/{session_id}/overrides",
                json={
                    "approved": True,
                    "approve_critique": True,
                    "human_notes": "Sign verified manually.",
                },
            )

        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "completed"
        assert body["has_pdf"] is True
        assert body["critique"]["accepted"] is True

    def test_http_error_mapping_for_missing_conflict_and_invalid_overrides(
        self,
        synthetic_lecture: LectureDTC,
    ) -> None:
        """Returns 404 for unknown sessions, 409 for non-paused state, and 422 for bad input."""
        preamble = build_canonical_preamble(synthetic_lecture.course_metadata)
        clean_tex = f"{preamble}\n\\begin{{document}}\nOK\n\\end{{document}}\n"
        orchestrator = PipelineOrchestrator(
            llm_client=FakeLlmClient(responses=[clean_tex]),
            critic_llm_client=FakeLlmClient(
                responses=[CritiqueReport(accepted=True, summary="OK", issues=[])]
            ),
            tex_compiler=FakeTexCompiler(),
            interrupt_before=[NODE_COMPILER],
        )

        with _make_client(orchestrator) as client:
            portal = client.portal
            assert portal is not None

            assert client.get("/sessions/unknown").status_code == 404
            assert (
                client.post("/sessions/unknown/overrides", json={"approved": True}).status_code
                == 404
            )

            async def _setup() -> str:
                sess = await orchestrator.dispatch_from_lecture(
                    synthetic_lecture,
                    session_id="http-errors-1",
                )
                await orchestrator.wait_for_session(sess.session_id)
                return sess.session_id

            session_id = portal.call(_setup)

            bad_block = client.post(
                f"/sessions/{session_id}/overrides",
                json={"block_overrides": [{"block_index": 99, "board_content": "x"}]},
            )
            assert bad_block.status_code == 422

            bad_state_key = client.post(
                f"/sessions/{session_id}/overrides",
                json={"state_updates": {"pdf_bytes": "forbidden"}},
            )
            assert bad_state_key.status_code == 422

            conflicting_critique = client.post(
                f"/sessions/{session_id}/overrides",
                json={
                    "approve_critique": True,
                    "critique_override": {"accepted": True, "summary": "dup", "issues": []},
                },
            )
            assert conflicting_critique.status_code == 422

            # Reject and fail session, then verify subsequent override returns 409 Conflict.
            reject_resp = client.post(
                f"/sessions/{session_id}/overrides",
                json={"approved": False, "reason": "Aborted by reviewer"},
            )
            assert reject_resp.status_code == 200
            assert reject_resp.json()["status"] == "failed"

            conflict_resp = client.post(
                f"/sessions/{session_id}/overrides",
                json={"approved": True},
            )
            assert conflict_resp.status_code == 409
