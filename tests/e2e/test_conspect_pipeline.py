"""End-to-end tests for the multi-agent conspect pipeline from DTC input to PDF.

Validates the complete LangGraph orchestration (`drafting` -> `critic` -> `compiler`
-> `patching`) using deterministic in-memory adapters (`FakeLlmClient`,
`FakeTexCompiler`, and `MemorySaver`) with zero external network calls.
"""

import pytest

from nestor.adapters.outbound.compiler.fake import MINIMAL_VALID_PDF_BYTES, FakeTexCompiler
from nestor.adapters.outbound.llm.fake import FakeLlmClient
from nestor.domain.contracts.dtc import LectureDTC
from nestor.pipeline.conspect.graph import (
    NODE_COMPILER,
    NODE_CRITIC,
    NODE_DRAFTING,
    NODE_PATCHING,
    build_conspect_graph,
)
from nestor.pipeline.conspect.nodes.drafting import build_canonical_preamble
from nestor.pipeline.conspect.state import (
    ConspectStatus,
    CritiqueIssue,
    CritiqueReport,
    CritiqueSeverity,
    create_initial_conspect_state,
)
from nestor.ports.compiler import CompilationResult, LatexErrorKind


def _build_e2e_lecture_payload() -> dict[str, object]:
    """Return a realistic serialized LectureDTC payload spanning math and low-confidence blocks."""
    return {
        "course_metadata": {
            "course_id": "MIPT-CALC-101",
            "course_title": "Mathematical Analysis I",
            "lecture_number": 4,
            "lecture_title": "First Remarkable Limit and Squeeze Theorem",
            "lecturer": "Prof. Petrov",
            "recorded_date": "2026-09-15",
            "language": "ru",
        },
        "blocks": [
            {
                "index": 0,
                "time_range": {"start": 0.0, "end": 55.0},
                "board_content": r"\lim_{x \to 0} \frac{\sin x}{x} = 1",
                "lector_speech": "Сегодня докажем первый замечательный предел для синуса.",
                "metadata": {
                    "confidence": 0.97,
                    "frame_snapshot_path": None,
                    "has_formula": True,
                },
            },
            {
                "index": 1,
                "time_range": {"start": 55.0, "end": 140.0},
                "board_content": r"\cos x < \frac{\sin x}{x} < 1, \quad 0 < |x| < \frac{\pi}{2}",
                "lector_speech": (
                    "Сравним площади треугольника и сектора единичной окружности, "
                    "затем применим теорему о зажатой функции."  # noqa: RUF001
                ),
                "metadata": {
                    "confidence": 0.93,
                    "frame_snapshot_path": None,
                    "has_formula": True,
                },
            },
            {
                "index": 2,
                "time_range": {"start": 140.0, "end": 195.0},
                "board_content": r"\lim_{x \to 0} \frac{1 - \cos x}{x^2} = \frac{1}{2}",
                "lector_speech": "Следствие про косинус записано в углу доски, проверьте коэффициент.",
                "metadata": {
                    "confidence": 0.62,
                    "frame_snapshot_path": "snapshots/block_002.png",
                    "has_formula": True,
                },
            },
        ],
    }


def _render_latex_document(
    lecture: LectureDTC,
    *,
    limit_rhs: str = "1",
    undefined_macro: str | None = None,
) -> str:
    """Render a complete Tectonic-compatible LaTeX document for deterministic E2E mocks."""
    preamble = build_canonical_preamble(lecture.course_metadata)
    extra_macro = f"\n{undefined_macro}\n" if undefined_macro else "\n"
    return (
        f"{preamble}\n\n"
        "\\begin{document}\n"
        "\\maketitle\n\n"
        "\\section{Первый замечательный предел}\n"
        "В данной лекции доказывается фундаментальный предел отношения $\\sin x$ к $x$.\n\n"  # noqa: RUF001
        "\\begin{theorem}[Первый замечательный предел]\\label{thm:first-remarkable-limit}\n"
        f"Справедливо равенство $\\lim_{{x \\to 0}} \\frac{{\\sin x}}{{x}} = {limit_rhs}$.\n"
        "\\end{theorem}\n\n"
        "\\begin{proof}\n"
        "Для $0 < |x| < \\frac{\\pi}{2}$ из сравнения площадей следует двойное неравенство "
        "$\\cos x < \\frac{\\sin x}{x} < 1$. По теореме о зажатой функции получаем предел.\n"  # noqa: RUF001
        f"\\end{{proof}}{extra_macro}"
        "% TODO: verify low-confidence block #2\n"
        "\\begin{corollary}\\label{cor:cos-limit}\n"
        "$\\lim_{x \\to 0} \\frac{1 - \\cos x}{x^2} = \\frac{1}{2}$.\n"
        "\\end{corollary}\n"
        "\\end{document}\n"
    )


@pytest.fixture
def e2e_lecture() -> LectureDTC:
    """Validate and return a realistic multi-block LectureDTC from raw JSON input."""
    return LectureDTC.model_validate(_build_e2e_lecture_payload())


class TestConspectPipelineE2E:
    """Offline end-to-end tests covering all core conspect pipeline execution paths."""

    @pytest.mark.asyncio
    async def test_green_path_dtc_to_compiled_pdf(self, e2e_lecture: LectureDTC) -> None:
        """Green path: DTC -> Drafting -> Critic (accepted) -> Compiler -> valid PDF."""
        clean_tex = _render_latex_document(e2e_lecture, limit_rhs="1")

        drafting_llm = FakeLlmClient(responses=[f"```latex\n{clean_tex}```"])
        critic_llm = FakeLlmClient(
            responses=[
                CritiqueReport(
                    accepted=True,
                    summary="All formulas, hypotheses, and low-confidence guards are accurate.",
                    issues=[],
                )
            ]
        )
        patcher_llm = FakeLlmClient()
        tex_compiler = FakeTexCompiler()

        graph = build_conspect_graph(
            llm_client=drafting_llm,
            critic_llm_client=critic_llm,
            patcher_llm_client=patcher_llm,
            tex_compiler=tex_compiler,
            use_memory_checkpointer=True,
        )
        initial_state = create_initial_conspect_state(e2e_lecture)
        config = {"configurable": {"thread_id": "e2e-green-path"}}

        final_state = await graph.ainvoke(initial_state, config=config)

        assert final_state["status"] == ConspectStatus.COMPLETED
        assert final_state["execution_trace"] == [NODE_DRAFTING, NODE_CRITIC, NODE_COMPILER]
        assert final_state["draft_attempts"] == 1
        assert final_state["patch_attempts"] == 0
        assert final_state["critique"] is not None
        assert final_state["critique"].accepted is True
        assert len(final_state["critique_history"]) == 1
        assert final_state["compiler_errors"] == []
        assert final_state["error_message"] is None
        assert final_state["compilation_result"] is not None
        assert final_state["compilation_result"].success is True
        assert final_state["pdf_bytes"] == MINIMAL_VALID_PDF_BYTES
        assert final_state["pdf_bytes"].startswith(b"%PDF-")

        # Verify normalized LaTeX and prompt propagation across agents
        assert final_state["draft_tex"] == clean_tex
        assert drafting_llm.call_count == 1
        assert drafting_llm.calls[0].response_model is None
        assert "MIPT-CALC-101" in drafting_llm.calls[0].prompt
        assert "LOW CONFIDENCE" in drafting_llm.calls[0].prompt

        assert critic_llm.call_count == 1
        assert critic_llm.calls[0].response_model is CritiqueReport
        assert "Ground-Truth DTC Lecture Blocks (3 total)" in critic_llm.calls[0].prompt
        assert "Line-Numbered LaTeX Draft Under Review" in critic_llm.calls[0].prompt

        assert patcher_llm.call_count == 0
        assert tex_compiler.call_count == 1
        assert tex_compiler.calls[0].source == clean_tex

        # Verify LangGraph MemorySaver persisted final state snapshot
        snapshot = await graph.aget_state(config)
        assert snapshot.values["status"] == ConspectStatus.COMPLETED
        assert snapshot.values["lecture"] == e2e_lecture
        assert snapshot.values["pdf_bytes"] == MINIMAL_VALID_PDF_BYTES

    @pytest.mark.asyncio
    async def test_critic_rejection_path_revises_and_compiles_pdf(
        self, e2e_lecture: LectureDTC
    ) -> None:
        """Critic rejection path: Drafting v1 -> Critic rejects -> Drafting v2 -> Critic approves -> PDF."""
        flawed_v1_tex = _render_latex_document(e2e_lecture, limit_rhs="0")
        revised_v2_tex = _render_latex_document(e2e_lecture, limit_rhs="1")
        flagged_line = next(
            idx
            for idx, line in enumerate(flawed_v1_tex.splitlines(), start=1)
            if r"\frac{\sin x}{x} = 0" in line
        )

        # Even if the model tries to return accepted=True alongside an ERROR issue,
        # normalize_critique_report must enforce rejection before routing.
        first_critique = CritiqueReport(
            accepted=True,
            summary="Sign/value mismatch on the first remarkable limit.",
            issues=[
                CritiqueIssue(
                    block_index=0,
                    line=flagged_line,
                    excerpt=r"\lim_{x \to 0} \frac{\sin x}{x} = 0",
                    severity=CritiqueSeverity.ERROR,
                    category="formula",
                    description="Draft states limit equals 0 instead of 1.",
                    suggestion=r"Replace `= 0` with `= 1` per DTC Block #0.",
                )
            ],
        )
        second_critique = CritiqueReport(
            accepted=True,
            summary="Formula fixed; minor advisory note on explicit domain.",
            issues=[
                CritiqueIssue(
                    block_index=2,
                    severity=CritiqueSeverity.WARNING,
                    category="notation",
                    description="Low-confidence corollary kept guarded with TODO.",
                )
            ],
        )

        drafting_llm = FakeLlmClient(responses=[flawed_v1_tex, revised_v2_tex])
        critic_llm = FakeLlmClient(responses=[first_critique, second_critique])
        patcher_llm = FakeLlmClient()
        tex_compiler = FakeTexCompiler()

        graph = build_conspect_graph(
            llm_client=drafting_llm,
            critic_llm_client=critic_llm,
            patcher_llm_client=patcher_llm,
            tex_compiler=tex_compiler,
            use_memory_checkpointer=True,
        )
        initial_state = create_initial_conspect_state(e2e_lecture, max_draft_attempts=3)
        config = {"configurable": {"thread_id": "e2e-critic-rejection"}}

        final_state = await graph.ainvoke(initial_state, config=config)

        assert final_state["status"] == ConspectStatus.COMPLETED
        assert final_state["execution_trace"] == [
            NODE_DRAFTING,
            NODE_CRITIC,
            NODE_DRAFTING,
            NODE_CRITIC,
            NODE_COMPILER,
        ]
        assert final_state["draft_attempts"] == 2
        assert final_state["patch_attempts"] == 0
        assert len(final_state["critique_history"]) == 2
        assert final_state["critique_history"][0].accepted is False
        assert final_state["critique_history"][1].accepted is True
        assert final_state["critique"] is not None
        assert final_state["critique"].accepted is True
        assert final_state["draft_tex"] == revised_v2_tex
        assert final_state["pdf_bytes"] == MINIMAL_VALID_PDF_BYTES

        # Verify Critic feedback was injected into Drafting v2 and prior history into Critic v2
        assert drafting_llm.call_count == 2
        revision_prompt = drafting_llm.calls[1].prompt
        assert "Revision Feedback from Critic Agent" in revision_prompt
        assert f"Line {flagged_line}" in revision_prompt
        assert "Draft states limit equals 0 instead of 1." in revision_prompt
        assert flawed_v1_tex.strip() in revision_prompt

        assert critic_llm.call_count == 2
        assert "Prior Critique History (Verify Resolution)" in critic_llm.calls[1].prompt
        assert "Round #1 [REJECTED]" in critic_llm.calls[1].prompt

        assert patcher_llm.call_count == 0
        assert tex_compiler.call_count == 1
        assert tex_compiler.calls[0].source == revised_v2_tex

    @pytest.mark.asyncio
    async def test_critic_rejection_budget_exhaustion_falls_back_to_compiler(
        self, e2e_lecture: LectureDTC
    ) -> None:
        """Budget guard: repeated Critic rejections exit to Compiler at max_draft_attempts."""
        draft_tex = _render_latex_document(e2e_lecture, limit_rhs="1")
        persistent_rejection = CritiqueReport(
            accepted=False,
            summary="Proof step still needs further expansion.",
            issues=[
                CritiqueIssue(
                    block_index=1,
                    severity=CritiqueSeverity.ERROR,
                    category="proof",
                    description="Expand geometric area inequality details.",
                )
            ],
        )

        drafting_llm = FakeLlmClient(responses=[draft_tex, draft_tex])
        critic_llm = FakeLlmClient(responses=[persistent_rejection, persistent_rejection])
        tex_compiler = FakeTexCompiler()

        graph = build_conspect_graph(
            llm_client=drafting_llm,
            critic_llm_client=critic_llm,
            patcher_llm_client=FakeLlmClient(),
            tex_compiler=tex_compiler,
        )
        initial_state = create_initial_conspect_state(e2e_lecture, max_draft_attempts=2)

        final_state = await graph.ainvoke(initial_state)

        assert final_state["execution_trace"] == [
            NODE_DRAFTING,
            NODE_CRITIC,
            NODE_DRAFTING,
            NODE_CRITIC,
            NODE_COMPILER,
        ]
        assert final_state["draft_attempts"] == 2
        assert final_state["critique"] is not None
        assert final_state["critique"].accepted is False
        assert final_state["status"] == ConspectStatus.COMPLETED
        assert final_state["pdf_bytes"] == MINIMAL_VALID_PDF_BYTES
        assert tex_compiler.call_count == 1

    @pytest.mark.asyncio
    async def test_compiler_recovery_path_patches_and_compiles_pdf(
        self, e2e_lecture: LectureDTC
    ) -> None:
        """Compiler recovery path: Compiler fails -> Patching repairs LaTeX -> Recompile -> PDF."""
        broken_tex = _render_latex_document(
            e2e_lecture,
            limit_rhs="1",
            undefined_macro=r"\undefinedtectonicmacro{x}",
        )
        repaired_tex = _render_latex_document(e2e_lecture, limit_rhs="1")
        broken_line = next(
            idx
            for idx, line in enumerate(broken_tex.splitlines(), start=1)
            if r"\undefinedtectonicmacro" in line
        )

        drafting_llm = FakeLlmClient(responses=[broken_tex])
        critic_llm = FakeLlmClient(
            responses=[CritiqueReport(accepted=True, summary="Mathematics verified.")]
        )
        patcher_llm = FakeLlmClient(responses=[repaired_tex])

        tex_compiler = FakeTexCompiler()
        tex_compiler.enqueue_syntax_error(
            message="Undefined control sequence.",
            line=broken_line,
            kind=LatexErrorKind.UNDEFINED_CONTROL_SEQUENCE,
            context=r"\undefinedtectonicmacro{x}",
        )
        tex_compiler.enqueue_result(
            CompilationResult(
                success=True,
                pdf_bytes=MINIMAL_VALID_PDF_BYTES,
                errors=[],
                log="Tectonic compiled repaired document without errors.",
            )
        )

        graph = build_conspect_graph(
            llm_client=drafting_llm,
            critic_llm_client=critic_llm,
            patcher_llm_client=patcher_llm,
            tex_compiler=tex_compiler,
            use_memory_checkpointer=True,
        )
        initial_state = create_initial_conspect_state(e2e_lecture, max_patch_attempts=3)
        config = {"configurable": {"thread_id": "e2e-compiler-recovery"}}

        final_state = await graph.ainvoke(initial_state, config=config)

        assert final_state["status"] == ConspectStatus.COMPLETED
        assert final_state["execution_trace"] == [
            NODE_DRAFTING,
            NODE_CRITIC,
            NODE_COMPILER,
            NODE_PATCHING,
            NODE_COMPILER,
        ]
        assert final_state["draft_attempts"] == 1
        assert final_state["patch_attempts"] == 1
        assert final_state["draft_tex"] == repaired_tex
        assert final_state["compiler_errors"] == []
        assert final_state["error_message"] is None
        assert final_state["pdf_bytes"] == MINIMAL_VALID_PDF_BYTES
        assert final_state["pdf_bytes"].startswith(b"%PDF-")

        assert tex_compiler.call_count == 2
        assert tex_compiler.calls[0].source == broken_tex
        assert tex_compiler.calls[1].source == repaired_tex

        assert patcher_llm.call_count == 1
        patch_prompt = patcher_llm.calls[0].prompt
        assert "[undefined_control_sequence]" in patch_prompt
        assert f"Line {broken_line}" in patch_prompt
        assert r"\undefinedtectonicmacro{x}" in patch_prompt
        assert "Raw LaTeX Compiler Output" in patch_prompt

    @pytest.mark.asyncio
    async def test_combined_critic_rejection_and_compiler_recovery_path(
        self, e2e_lecture: LectureDTC
    ) -> None:
        """Combined path: Critic rejects v1 -> Drafting v2 has TeX bug -> Patching fixes -> PDF."""
        v1_math_error = _render_latex_document(e2e_lecture, limit_rhs="-1")
        v2_tex_bug = _render_latex_document(
            e2e_lecture,
            limit_rhs="1",
            undefined_macro=r"\badlatexbrace{",
        )
        v3_clean = _render_latex_document(e2e_lecture, limit_rhs="1")

        drafting_llm = FakeLlmClient(responses=[v1_math_error, v2_tex_bug])
        critic_llm = FakeLlmClient(
            responses=[
                CritiqueReport(
                    accepted=False,
                    summary="Sign error on limit RHS.",
                    issues=[
                        CritiqueIssue(
                            block_index=0,
                            severity=CritiqueSeverity.ERROR,
                            category="formula",
                            description="Limit equals 1, not -1.",
                        )
                    ],
                ),
                CritiqueReport(accepted=True, summary="Mathematical content verified."),
            ]
        )
        patcher_llm = FakeLlmClient(responses=[v3_clean])

        tex_compiler = FakeTexCompiler()
        tex_compiler.enqueue_syntax_error(
            message="Missing } inserted.",
            line=30,
            kind=LatexErrorKind.MISSING_DELIMITER,
            context=r"\badlatexbrace{",
        )
        tex_compiler.enqueue_result(
            CompilationResult(
                success=True,
                pdf_bytes=MINIMAL_VALID_PDF_BYTES,
                errors=[],
                log="Tectonic compiled repaired v3 cleanly.",
            )
        )

        graph = build_conspect_graph(
            llm_client=drafting_llm,
            critic_llm_client=critic_llm,
            patcher_llm_client=patcher_llm,
            tex_compiler=tex_compiler,
            use_memory_checkpointer=True,
        )
        initial_state = create_initial_conspect_state(
            e2e_lecture,
            max_draft_attempts=3,
            max_patch_attempts=2,
        )
        config = {"configurable": {"thread_id": "e2e-combined-recovery"}}

        final_state = await graph.ainvoke(initial_state, config=config)

        assert final_state["status"] == ConspectStatus.COMPLETED
        assert final_state["execution_trace"] == [
            NODE_DRAFTING,
            NODE_CRITIC,
            NODE_DRAFTING,
            NODE_CRITIC,
            NODE_COMPILER,
            NODE_PATCHING,
            NODE_COMPILER,
        ]
        assert final_state["draft_attempts"] == 2
        assert final_state["patch_attempts"] == 1
        assert final_state["pdf_bytes"] == MINIMAL_VALID_PDF_BYTES
        assert tex_compiler.calls[0].source == v2_tex_bug
        assert tex_compiler.calls[1].source == v3_clean

    @pytest.mark.asyncio
    async def test_compiler_recovery_budget_exhaustion_terminates_as_failed(
        self, e2e_lecture: LectureDTC
    ) -> None:
        """Failure path: unrecoverable TeX errors exhaust patch budget and mark run FAILED."""
        broken_tex = _render_latex_document(
            e2e_lecture,
            limit_rhs="1",
            undefined_macro=r"\persistentbrokenmacro",
        )

        drafting_llm = FakeLlmClient(responses=[broken_tex])
        critic_llm = FakeLlmClient(responses=[CritiqueReport(accepted=True, summary="Math OK.")])
        patcher_llm = FakeLlmClient(responses=[broken_tex, broken_tex])

        tex_compiler = FakeTexCompiler()
        for _ in range(3):
            tex_compiler.enqueue_syntax_error(
                message="Undefined control sequence.",
                line=25,
                kind=LatexErrorKind.UNDEFINED_CONTROL_SEQUENCE,
                context=r"\persistentbrokenmacro",
            )

        graph = build_conspect_graph(
            llm_client=drafting_llm,
            critic_llm_client=critic_llm,
            patcher_llm_client=patcher_llm,
            tex_compiler=tex_compiler,
        )
        initial_state = create_initial_conspect_state(e2e_lecture, max_patch_attempts=2)

        final_state = await graph.ainvoke(initial_state)

        assert final_state["status"] == ConspectStatus.FAILED
        assert final_state["execution_trace"] == [
            NODE_DRAFTING,
            NODE_CRITIC,
            NODE_COMPILER,
            NODE_PATCHING,
            NODE_COMPILER,
            NODE_PATCHING,
            NODE_COMPILER,
        ]
        assert final_state["patch_attempts"] == 2
        assert final_state["pdf_bytes"] is None
        assert len(final_state["compiler_errors"]) == 1
        assert final_state["error_message"] == "LaTeX compilation failed after 2 patch attempt(s)."
        assert tex_compiler.call_count == 3
        assert patcher_llm.call_count == 2
