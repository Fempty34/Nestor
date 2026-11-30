"""Unit tests for the conspect Drafting agent node and prompt builders."""

from datetime import date
from typing import Any

import pytest

from nestor.adapters.outbound.compiler.fake import MINIMAL_VALID_PDF_BYTES, FakeTexCompiler
from nestor.adapters.outbound.llm.fake import FakeLlmClient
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
)
from nestor.pipeline.conspect.nodes.drafting import (
    DEFAULT_DRAFTING_TEMPERATURE,
    DraftingError,
    build_canonical_preamble,
    build_drafting_system_prompt,
    build_drafting_user_prompt,
    create_drafting_node,
    escape_latex_text,
    format_dtc_blocks_for_prompt,
    normalize_generated_latex,
)
from nestor.pipeline.conspect.state import (
    ConspectState,
    ConspectStatus,
    CritiqueIssue,
    CritiqueReport,
    CritiqueSeverity,
    create_initial_conspect_state,
)
from nestor.ports.llm import LlmProviderError


def _make_full_tex_document(*, section_title: str = "First Remarkable Limit") -> str:
    """Return a realistic Tectonic-ready LaTeX document for FakeLlmClient responses."""
    return (
        "\\documentclass[11pt,a4paper]{article}\n"
        "\\usepackage{amsmath,amssymb,amsthm,mathtools}\n"
        "\\usepackage{fontspec}\n"
        "\\usepackage{polyglossia}\n"
        "\\setdefaultlanguage{russian}\n"
        "\\begin{document}\n"
        "\\maketitle\n"
        f"\\section{{{section_title}}}\n"
        "\\begin{theorem}[First Remarkable Limit]\\label{thm:sinx-over-x}\n"
        "$\\lim_{x \\to 0} \\frac{\\sin x}{x} = 1$.\n"
        "\\end{theorem}\n"
        "\\begin{proof}\n"
        "Using the area comparison $\\cos x < \\frac{\\sin x}{x} < 1$ and the Squeeze Theorem, "
        "we obtain the limit.\n"
        "\\end{proof}\n"
        "\\end{document}\n"
    )


class TestPreambleAndPrompts:
    """Tests for canonical Tectonic preamble and prompt engineering helpers."""

    def test_escape_latex_text_escapes_special_characters(self) -> None:
        """Verify special LaTeX characters in metadata are escaped safely."""
        raw = "Math & CS_101: 100% #1 {A} $x$ ~ ^ \\"
        escaped = escape_latex_text(raw)

        assert r"\&" in escaped
        assert r"\_" in escaped
        assert r"\%" in escaped
        assert r"\#" in escaped
        assert r"\{" in escaped
        assert r"\}" in escaped
        assert r"\$" in escaped
        assert r"\textasciitilde{}" in escaped
        assert r"\textasciicircum{}" in escaped
        assert r"\textbackslash{}" in escaped

    def test_build_canonical_preamble_russian_tectonic_setup(
        self, sample_course_metadata: CourseMetadata
    ) -> None:
        """Verify Russian metadata yields XeTeX/polyglossia setup and Russian theorem labels."""
        preamble = build_canonical_preamble(sample_course_metadata)

        assert r"\documentclass[11pt,a4paper]{article}" in preamble
        assert r"\usepackage{amsmath,amssymb,amsthm,mathtools}" in preamble
        assert r"\usepackage{enumitem}" in preamble
        assert r"\usepackage{fontspec}" in preamble
        assert r"\usepackage{polyglossia}" in preamble
        assert r"\setdefaultlanguage{russian}" in preamble
        assert r"\setotherlanguage{english}" in preamble
        assert r"\IfFontExistsTF{CMU Serif}" in preamble
        assert r"\setmainfont{CMU Serif}" in preamble
        assert "inputenc" not in preamble
        assert "fontenc" not in preamble
        assert r"\numberwithin{equation}{section}" in preamble
        assert r"\newtheorem{theorem}{Теорема}[section]" in preamble
        assert r"\newtheorem{definition}{Определение}[section]" in preamble
        assert r"\newtheorem*{example}{Пример}" in preamble
        assert r"\newtheorem*{remark}{Замечание}" in preamble
        assert r"\author{Prof. Petrov}" in preamble
        assert r"\date{2026-09-01}" in preamble

    def test_build_canonical_preamble_english_and_escaped_metadata(self) -> None:
        """Verify English metadata uses English theorem labels and escapes special chars."""
        meta = CourseMetadata(
            course_id="CS_201",
            course_title="Algorithms & Complexity",
            lecture_number=3,
            lecture_title="O_notation & 100% Bounds",
            lecturer="Dr. A_Smith",
            recorded_date=date(2026, 10, 15),
            language="en-US",
        )
        preamble = build_canonical_preamble(meta)

        assert r"\setdefaultlanguage{english}" in preamble
        assert r"\usepackage{enumitem}" in preamble
        assert r"\numberwithin{equation}{section}" in preamble
        assert r"\newtheorem{theorem}{Theorem}[section]" in preamble
        assert r"\newtheorem{definition}{Definition}[section]" in preamble
        assert r"\newtheorem*{example}{Example}" in preamble
        assert r"\newtheorem*{remark}{Remark}" in preamble
        assert r"Algorithms \& Complexity --- Lecture 3: O\_notation \& 100\% Bounds" in preamble
        assert r"\author{Dr. A\_Smith}" in preamble

    def test_build_drafting_system_prompt_contains_conventions_and_prohibitions(self) -> None:
        """Verify system prompt enforces textbook conventions and forbids pdflatex legacy hacks."""
        system_prompt = build_drafting_system_prompt("ru")

        assert "Russian" in system_prompt
        assert r"\section" in system_prompt
        assert r"\subsection" in system_prompt
        assert r"\begin{definition}[Optional Title]" in system_prompt
        assert r"\begin{enumerate}" in system_prompt
        assert r"\begin{equation}" in system_prompt
        assert r"\begin{cases}" in system_prompt
        assert r"\[...\]" in system_prompt
        assert r"\begin{proof}" in system_prompt
        assert "definition" in system_prompt
        assert "theorem" in system_prompt
        assert "align" in system_prompt
        assert "Задача Коши" in system_prompt
        assert "inputenc" in system_prompt
        assert "fontenc" in system_prompt
        assert "Do NOT emit legacy `pdflatex` encoding packages" in system_prompt
        assert "Do NOT emit bare subscripts (`_`)" in system_prompt
        assert r"\frac" in system_prompt
        assert r"\dot" in system_prompt
        assert r"\ddot" in system_prompt
        assert r"\mathbb" in system_prompt
        assert r"\lambda" in system_prompt
        assert "Do NOT wrap the response in Markdown code fences" in system_prompt
        assert "Do NOT fabricate or hallucinate" in system_prompt
        assert "% TODO: verify low-confidence block #" in system_prompt

    def test_format_dtc_blocks_flags_low_confidence(
        self, sample_course_metadata: CourseMetadata
    ) -> None:
        """Verify blocks below LOW_CONFIDENCE_THRESHOLD are explicitly flagged."""
        lecture = LectureDTC(
            course_metadata=sample_course_metadata,
            blocks=[
                DTCBlock(
                    index=0,
                    time_range=TimeRange(start=0.0, end=30.0),
                    board_content=r"\int_0^1 x^2\,dx = \frac{1}{3}",
                    lector_speech="",
                    metadata=DTCBlockMetadata(confidence=0.95, has_formula=True),
                ),
                DTCBlock(
                    index=1,
                    time_range=TimeRange(start=30.0, end=65.0),
                    board_content="",
                    lector_speech="Unclear chalk note near the corner.",
                    metadata=DTCBlockMetadata(confidence=0.45, has_formula=False),
                ),
            ],
        )

        formatted = format_dtc_blocks_for_prompt(lecture)

        assert "[Block #0 | 00:00:00 - 00:00:30 | confidence=0.95, has_formula=true]" in formatted
        assert "Speech: (none)" in formatted
        assert "[Block #1 | 00:00:30 - 00:01:05 | confidence=0.45, LOW CONFIDENCE]" in formatted
        assert "Board: (none)" in formatted

    def test_build_drafting_user_prompt_includes_critique_on_revision(
        self, synthetic_lecture: LectureDTC
    ) -> None:
        """Verify revision prompt carries Critic feedback, issues, and previous draft."""
        critique = CritiqueReport(
            accepted=False,
            summary="Missing positivity domain for x near 0.",
            issues=[
                CritiqueIssue(
                    block_index=2,
                    severity=CritiqueSeverity.ERROR,
                    category="formula",
                    description="Inequality cos(x) < sin(x)/x < 1 requires 0 < |x| < pi/2.",
                    suggestion="State the domain restriction explicitly in the proof.",
                )
            ],
        )
        prior_draft = _make_full_tex_document()

        prompt = build_drafting_user_prompt(
            synthetic_lecture,
            critique=critique,
            previous_draft=prior_draft,
        )

        assert "Revision Feedback from Critic Agent" in prompt
        assert "Missing positivity domain for x near 0." in prompt
        assert "[ERROR] (formula, Block #2)" in prompt
        assert "State the domain restriction explicitly in the proof." in prompt
        assert "Previous LaTeX draft to revise:" in prompt
        assert r"\section{First Remarkable Limit}" in prompt

    def test_build_drafting_user_prompt_includes_line_locations_when_present(
        self, synthetic_lecture: LectureDTC
    ) -> None:
        """Verify line-level Critic locations and excerpts are forwarded to Drafting."""
        critique = CritiqueReport(
            accepted=False,
            summary="Sign error in display equation.",
            issues=[
                CritiqueIssue(
                    block_index=0,
                    line=9,
                    end_line=10,
                    excerpt=r"\lim_{x \to 0} \frac{\sin x}{x} = -1",
                    severity=CritiqueSeverity.ERROR,
                    category="formula",
                    description="Wrong limit value.",
                    suggestion="Change -1 to 1.",
                )
            ],
        )
        prompt = build_drafting_user_prompt(
            synthetic_lecture,
            critique=critique,
            previous_draft=_make_full_tex_document(),
        )

        assert "[ERROR] (formula, Block #0, Lines 9-10)" in prompt
        assert r"Excerpt: \lim_{x \to 0} \frac{\sin x}{x} = -1" in prompt


class TestNormalizeGeneratedLatex:
    """Tests for post-processing and fallback wrapping of LLM LaTeX outputs."""

    def test_strips_markdown_fences_and_surrounding_prose(
        self, sample_course_metadata: CourseMetadata
    ) -> None:
        """Verify accidental markdown code fences and outer commentary are removed."""
        raw = (
            "Here is the generated LaTeX document:\n"
            "```latex\n" + _make_full_tex_document() + "```\n"
            "Hope this helps!"
        )
        normalized = normalize_generated_latex(raw, sample_course_metadata)

        assert normalized.startswith(r"\documentclass[11pt,a4paper]{article}")
        assert normalized.endswith("\\end{document}\n")
        assert "```" not in normalized
        assert "Here is the generated" not in normalized
        assert "Hope this helps!" not in normalized

    def test_appends_end_document_when_truncated(
        self, sample_course_metadata: CourseMetadata
    ) -> None:
        """Verify missing \\end{document} is appended when \\begin{document} is present."""
        raw = "\\documentclass{article}\n\\begin{document}\n\\section{Intro}\nText."
        normalized = normalize_generated_latex(raw, sample_course_metadata)

        assert normalized.endswith("\\end{document}\n")

    def test_wraps_body_only_response_with_canonical_preamble(
        self, sample_course_metadata: CourseMetadata
    ) -> None:
        """Verify body-only LLM output is wrapped in the canonical Tectonic preamble."""
        body_only = "\\section{Limits}\n\\begin{definition}\nA limit.\n\\end{definition}"
        normalized = normalize_generated_latex(body_only, sample_course_metadata)

        assert normalized.startswith(r"\documentclass[11pt,a4paper]{article}")
        assert r"\setdefaultlanguage{russian}" in normalized
        assert r"\begin{document}" in normalized
        assert r"\maketitle" in normalized
        assert r"\section{Limits}" in normalized
        assert normalized.endswith("\\end{document}\n")

    @pytest.mark.parametrize("empty_payload", ["", "   \n\t ", "```latex\n   \n```"])
    def test_empty_output_raises_drafting_error(
        self, sample_course_metadata: CourseMetadata, empty_payload: str
    ) -> None:
        """Verify empty or whitespace-only completions raise DraftingError."""
        with pytest.raises(DraftingError, match="empty"):
            normalize_generated_latex(empty_payload, sample_course_metadata)


class TestDraftingNodeWithFakeLlmClient:
    """Async unit tests for create_drafting_node and LangGraph wiring using FakeLlmClient."""

    @pytest.mark.asyncio
    async def test_initial_draft_generates_latex_and_updates_state(
        self, synthetic_lecture: LectureDTC
    ) -> None:
        """Verify initial Drafting pass calls FakeLlmClient and populates ConspectState."""
        expected_tex = _make_full_tex_document()
        fake_llm = FakeLlmClient(responses=[f"```latex\n{expected_tex}```"])
        node = create_drafting_node(
            fake_llm,
            model="anthropic/claude-opus-5.5",
            temperature=0.1,
            max_tokens=4096,
        )
        state = create_initial_conspect_state(synthetic_lecture)

        update = await node(state)

        assert update["status"] == ConspectStatus.DRAFTING
        assert update["draft_tex"] == expected_tex
        assert update["draft_attempts"] == 1
        assert update["execution_trace"] == [NODE_DRAFTING]

        assert fake_llm.call_count == 1
        call = fake_llm.last_call
        assert call is not None
        assert call.model == "anthropic/claude-opus-5.5"
        assert call.temperature == 0.1
        assert call.max_tokens == 4096
        assert call.response_model is None
        assert call.system_instruction is not None
        assert "Tectonic" in call.system_instruction
        assert r"\lim_{x \to 0} \frac{\sin x}{x} = 1" in call.prompt
        assert "Revision Feedback from Critic Agent" not in call.prompt

    @pytest.mark.asyncio
    async def test_revision_pass_includes_critique_and_increments_attempts(
        self, synthetic_lecture: LectureDTC
    ) -> None:
        """Verify rejected critique triggers revision prompt and increments draft_attempts."""
        v1_tex = _make_full_tex_document(section_title="Initial Draft")
        v2_tex = _make_full_tex_document(section_title="Revised Remarkable Limit")
        fake_llm = FakeLlmClient(responses=[v2_tex])
        node = create_drafting_node(fake_llm)

        state: ConspectState = {
            "lecture": synthetic_lecture,
            "status": ConspectStatus.CRITIQUING,
            "draft_tex": v1_tex,
            "draft_attempts": 1,
            "critique": CritiqueReport(
                accepted=False,
                summary="Clarify Squeeze Theorem hypothesis.",
                issues=[
                    CritiqueIssue(
                        block_index=2,
                        severity=CritiqueSeverity.ERROR,
                        category="proof",
                        description="Explain why cos(x) -> 1 as x -> 0.",
                        suggestion="Mention continuity of cosine at 0.",
                    )
                ],
            ),
        }

        update = await node(state)

        assert update["draft_tex"] == v2_tex
        assert update["draft_attempts"] == 2
        assert update["status"] == ConspectStatus.DRAFTING
        assert fake_llm.last_call is not None
        assert fake_llm.last_call.temperature == DEFAULT_DRAFTING_TEMPERATURE
        assert "Clarify Squeeze Theorem hypothesis." in fake_llm.last_call.prompt
        assert "Mention continuity of cosine at 0." in fake_llm.last_call.prompt
        assert r"\section{Initial Draft}" in fake_llm.last_call.prompt

    @pytest.mark.asyncio
    async def test_multi_iteration_revision_feeds_current_and_prior_critiques(
        self, synthetic_lecture: LectureDTC
    ) -> None:
        """Verify 3rd+ drafting pass includes both current feedback and earlier critique history."""
        round1 = CritiqueReport(
            accepted=False,
            summary="Sign error in remarkable limit.",
            issues=[
                CritiqueIssue(
                    block_index=0,
                    line=6,
                    severity=CritiqueSeverity.ERROR,
                    category="formula",
                    description="Limit was -1 instead of 1.",
                )
            ],
        )
        round2 = CritiqueReport(
            accepted=False,
            summary="Missing continuity hypothesis in Squeeze Theorem proof.",
            issues=[
                CritiqueIssue(
                    block_index=2,
                    line=9,
                    severity=CritiqueSeverity.ERROR,
                    category="hypothesis",
                    description="State 0 < |x| < pi/2 before dividing by sin x.",
                    suggestion="Add domain restriction 0 < |x| < pi/2.",
                )
            ],
        )
        v2_tex = _make_full_tex_document(section_title="Draft Two")
        v3_tex = _make_full_tex_document(section_title="Draft Three")
        fake_llm = FakeLlmClient(responses=[v3_tex])
        node = create_drafting_node(fake_llm)

        state: ConspectState = {
            "lecture": synthetic_lecture,
            "status": ConspectStatus.CRITIQUING,
            "draft_tex": v2_tex,
            "draft_attempts": 2,
            "critique": round2,
            "critique_history": [round1, round2],
        }

        update = await node(state)

        assert update["draft_tex"] == v3_tex
        assert update["draft_attempts"] == 3
        assert fake_llm.last_call is not None
        prompt = fake_llm.last_call.prompt
        assert "Earlier Critique History (Avoid Regressions)" in prompt
        assert "Round #1: Sign error in remarkable limit." in prompt
        assert "Limit was -1 instead of 1." in prompt
        assert "Missing continuity hypothesis in Squeeze Theorem proof." in prompt
        assert "Add domain restriction 0 < |x| < pi/2." in prompt

    @pytest.mark.asyncio
    async def test_empty_llm_response_raises_drafting_error(
        self, synthetic_lecture: LectureDTC
    ) -> None:
        """Verify empty LLM output fails loudly instead of writing an empty draft."""
        fake_llm = FakeLlmClient(responses=["   "])
        node = create_drafting_node(fake_llm)
        state = create_initial_conspect_state(synthetic_lecture)

        with pytest.raises(DraftingError, match="empty"):
            await node(state)

    @pytest.mark.asyncio
    async def test_llm_provider_error_propagates(self, synthetic_lecture: LectureDTC) -> None:
        """Verify upstream LlmProviderError from client is not swallowed."""
        fake_llm = FakeLlmClient(error_to_raise=LlmProviderError("Upstream 503"))
        node = create_drafting_node(fake_llm)
        state = create_initial_conspect_state(synthetic_lecture)

        with pytest.raises(LlmProviderError, match="Upstream 503"):
            await node(state)

    @pytest.mark.asyncio
    async def test_graph_end_to_end_revision_loop_with_fake_llm_and_compiler(
        self, synthetic_lecture: LectureDTC
    ) -> None:
        """Verify build_conspect_graph(llm_client=...) runs full draft->critic->draft->compile loop."""
        v1_tex = _make_full_tex_document(section_title="Draft One")
        v2_tex = _make_full_tex_document(section_title="Draft Two")
        fake_llm = FakeLlmClient(responses=[v1_tex, v2_tex])
        fake_compiler = FakeTexCompiler()

        critic_calls = 0

        async def revising_critic(state: ConspectState) -> dict[str, Any]:
            nonlocal critic_calls
            critic_calls += 1
            if critic_calls == 1:
                assert r"\section{Draft One}" in state["draft_tex"]
                report = CritiqueReport(
                    accepted=False,
                    summary="Needs tighter domain statement.",
                    issues=[
                        CritiqueIssue(
                            block_index=2,
                            category="proof",
                            description="State neighborhood around 0.",
                        )
                    ],
                )
            else:
                assert r"\section{Draft Two}" in state["draft_tex"]
                report = CritiqueReport(accepted=True, summary="All proofs verified.")

            return {
                "status": ConspectStatus.CRITIQUING,
                "critique": report,
                "critique_history": [report],
                "execution_trace": [NODE_CRITIC],
            }

        graph = build_conspect_graph(
            llm_client=fake_llm,
            critic_node=revising_critic,
            tex_compiler=fake_compiler,
            use_memory_checkpointer=True,
        )
        initial_state = create_initial_conspect_state(synthetic_lecture, max_draft_attempts=3)
        config = {"configurable": {"thread_id": "drafting-e2e-01"}}

        final_state = await graph.ainvoke(initial_state, config=config)

        assert final_state["status"] == ConspectStatus.COMPLETED
        assert final_state["draft_attempts"] == 2
        assert final_state["draft_tex"] == v2_tex
        assert final_state["pdf_bytes"] == MINIMAL_VALID_PDF_BYTES
        assert final_state["execution_trace"] == [
            NODE_DRAFTING,
            NODE_CRITIC,
            NODE_DRAFTING,
            NODE_CRITIC,
            NODE_COMPILER,
        ]
        assert fake_llm.call_count == 2
        assert fake_compiler.call_count == 1
        assert fake_compiler.last_call is not None
        assert fake_compiler.last_call.source == v2_tex
