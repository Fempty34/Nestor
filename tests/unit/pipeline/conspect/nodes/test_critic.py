"""Unit tests for the conspect Critic agent node, prompts, and normalization."""

from typing import Any

import pytest

from nestor.adapters.outbound.compiler.fake import MINIMAL_VALID_PDF_BYTES, FakeTexCompiler
from nestor.adapters.outbound.llm.fake import FakeLlmClient
from nestor.domain.contracts.dtc import LectureDTC
from nestor.pipeline.conspect.graph import (
    NODE_COMPILER,
    NODE_CRITIC,
    NODE_DRAFTING,
    build_conspect_graph,
)
from nestor.pipeline.conspect.nodes.critic import (
    CRITIC_CATEGORIES,
    DEFAULT_CRITIC_TEMPERATURE,
    CriticError,
    build_critic_system_prompt,
    build_critic_user_prompt,
    create_critic_node,
    detect_unwrapped_math_issues,
    format_numbered_latex,
    normalize_critique_report,
)
from nestor.pipeline.conspect.state import (
    ConspectState,
    ConspectStatus,
    CritiqueIssue,
    CritiqueReport,
    CritiqueSeverity,
    create_initial_conspect_state,
)
from nestor.ports.llm import (
    LlmProviderError,
    LlmResponse,
    LlmSchemaValidationError,
)


class _RawUnparsedLlmClient:
    """Minimal LlmClient stub returning unparsed LlmResponse payloads."""

    def __init__(self, raw_content: str) -> None:
        self._raw_content = raw_content

    async def generate(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> LlmResponse[str]:
        return LlmResponse[str](content=self._raw_content, parsed=None)

    async def generate_structured[T: Any](
        self,
        prompt: str,
        response_model: type[T],
        *,
        system_instruction: str | None = None,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> LlmResponse[T]:
        return LlmResponse[T](content=self._raw_content, parsed=None, model="raw-stub")


def _make_sample_tex(*, wrong_limit: bool = False) -> str:
    """Return a numbered-friendly Tectonic LaTeX draft for Critic testing."""
    limit_rhs = "-1" if wrong_limit else "1"
    return (
        "\\documentclass[11pt,a4paper]{article}\n"
        "\\usepackage{amsmath,amssymb,amsthm,mathtools}\n"
        "\\begin{document}\n"
        "\\section{First Remarkable Limit}\n"
        "\\begin{theorem}[First Remarkable Limit]\n"
        f"$\\lim_{{x \\to 0}} \\frac{{\\sin x}}{{x}} = {limit_rhs}$.\n"
        "\\end{theorem}\n"
        "\\begin{proof}\n"
        "Using $\\cos x < \\frac{\\sin x}{x} < 1$ and the Squeeze Theorem.\n"
        "\\end{proof}\n"
        "\\end{document}\n"
    )


class TestCriticPromptsAndFormatting:
    """Tests for line-numbered LaTeX formatting and strict verification prompts."""

    def test_format_numbered_latex_adds_one_based_line_numbers(self) -> None:
        """Verify every line receives a 1-based line prefix for exact error anchoring."""
        tex = "\\documentclass{article}\n\\begin{document}\nHello\n\\end{document}"
        numbered = format_numbered_latex(tex)

        assert numbered == (
            "   1 | \\documentclass{article}\n"
            "   2 | \\begin{document}\n"
            "   3 | Hello\n"
            "   4 | \\end{document}"
        )

    def test_format_numbered_latex_empty_returns_marker(self) -> None:
        """Verify empty draft produces explicit empty marker."""
        assert format_numbered_latex("") == "(empty)"

    def test_build_critic_system_prompt_enforces_strict_verification_pillars(self) -> None:
        """Verify prompt enforces formula checking, logic rigor, hallucination elimination, and line locations."""
        prompt = build_critic_system_prompt("ru")

        assert "Russian" in prompt
        assert "Formula Fact-Checking" in prompt
        assert "Logical Consistency" in prompt
        assert "Hallucination Elimination" in prompt
        assert "LOW CONFIDENCE" in prompt
        assert "`accepted`" in prompt
        assert "`issues`" in prompt
        assert "`line`" in prompt
        assert "`end_line`" in prompt
        assert "`excerpt`" in prompt
        for category in CRITIC_CATEGORIES:
            assert f"`{category}`" in prompt

    def test_build_critic_user_prompt_includes_dtc_numbered_tex_and_history(
        self, synthetic_lecture: LectureDTC
    ) -> None:
        """Verify user prompt supplies DTC ground truth, numbered LaTeX, and prior critiques."""
        prior = [
            CritiqueReport(
                accepted=False,
                summary="Sign error in limit.",
                issues=[
                    CritiqueIssue(
                        line=6,
                        severity=CritiqueSeverity.ERROR,
                        category="formula",
                        description="Limit equals 1, not -1.",
                    )
                ],
            )
        ]
        prompt = build_critic_user_prompt(
            synthetic_lecture,
            _make_sample_tex(),
            prior_critiques=prior,
        )

        assert "Ground-Truth DTC Lecture Blocks (3 total)" in prompt
        assert r"[Block #0 | 00:00:00 - 00:00:45" in prompt
        assert "Prior Critique History (Verify Resolution)" in prompt
        assert "Round #1 [REJECTED]: Sign error in limit." in prompt
        assert "Line-Numbered LaTeX Draft Under Review" in prompt
        assert "   6 | $\\lim_{x \\to 0} \\frac{\\sin x}{x} = 1$." in prompt


class TestNormalizeCritiqueReport:
    """Tests for deterministic safety invariants and line-bound sanitization."""

    def test_forces_rejection_when_error_issue_is_present(self) -> None:
        """Verify accepted=True is overridden to False whenever an ERROR issue exists."""
        tex = _make_sample_tex(wrong_limit=True)
        unsafe_report = CritiqueReport(
            accepted=True,
            summary="",
            issues=[
                CritiqueIssue(
                    block_index=0,
                    line=6,
                    severity=CritiqueSeverity.ERROR,
                    category="formula",
                    description="Sign flip on RHS of limit.",
                )
            ],
        )

        normalized = normalize_critique_report(unsafe_report, tex)

        assert normalized.accepted is False
        assert normalized.summary != ""
        assert normalized.issues[0].line == 6

    def test_allows_acceptance_with_advisory_warnings_only(self) -> None:
        """Verify WARNING-only issues do not force rejection."""
        tex = _make_sample_tex()
        report = CritiqueReport(
            accepted=True,
            summary="Mathematically sound; minor notation remark.",
            issues=[
                CritiqueIssue(
                    line=9,
                    severity=CritiqueSeverity.WARNING,
                    category="notation",
                    description="Consider adding explicit domain 0 < |x| < pi/2.",
                )
            ],
        )

        normalized = normalize_critique_report(report, tex)

        assert normalized.accepted is True
        assert len(normalized.issues) == 1
        assert normalized.issues[0].line == 9

    def test_sanitizes_out_of_bounds_line_locations(self) -> None:
        """Verify hallucinated line bounds are cleared or clamped against actual line count."""
        tex = "line1\nline2\nline3\n"
        report = CritiqueReport(
            accepted=False,
            summary="Two line checks.",
            issues=[
                CritiqueIssue(
                    line=99,
                    end_line=105,
                    excerpt="  phantom line  ",
                    severity=CritiqueSeverity.ERROR,
                    category="hallucination",
                    description="Out of range start line.",
                ),
                CritiqueIssue(
                    line=2,
                    end_line=50,
                    excerpt="   ",
                    severity=CritiqueSeverity.ERROR,
                    category="formula",
                    description="Span end exceeds file length.",
                ),
            ],
        )

        normalized = normalize_critique_report(report, tex)

        assert normalized.issues[0].line is None
        assert normalized.issues[0].end_line is None
        assert normalized.issues[0].excerpt == "phantom line"
        assert normalized.issues[1].line == 2
        assert normalized.issues[1].end_line == 3
        assert normalized.issues[1].excerpt is None

    def test_detects_unwrapped_math_tokens_in_prose_and_forces_rejection(self) -> None:
        """Verify bare subscripts, superscripts, and math macros in prose are flagged as ERROR."""
        tex = (
            "\\documentclass[11pt,a4paper]{article}\n"
            "\\begin{document}\n"
            "Consider masses m_1 and m_2 with x^2 and \\lambda > 0.\n"
            "Force F = G \\frac{m_1 m_2}{r^2} with \\dot{x} and \\mathbb{R}.\n"
            "Valid inline $m_1 + m_2 = \\frac{1}{2}$ and escaped\\_name in prose.\n"
            "\\begin{equation}\\label{eq:m_1}\n"
            "\\ddot{x} + \\lambda x = 0\n"
            "\\end{equation}\n"
            "\\end{document}\n"
        )
        issues = detect_unwrapped_math_issues(tex)
        assert [issue.line for issue in issues] == [3, 4]
        assert all(issue.severity == CritiqueSeverity.ERROR for issue in issues)
        assert all(issue.category == "notation" for issue in issues)

        clean_llm_report = CritiqueReport(accepted=True, summary="Looks good.", issues=[])
        normalized = normalize_critique_report(clean_llm_report, tex)
        assert normalized.accepted is False
        assert len(normalized.issues) == 2


class TestCriticNodeWithFakeLlmClient:
    """Async unit tests for create_critic_node and end-to-end Drafting<->Critic wiring."""

    @pytest.mark.asyncio
    async def test_approves_verified_draft_and_updates_state(
        self, synthetic_lecture: LectureDTC
    ) -> None:
        """Verify valid draft returns accepted CritiqueReport and appends history/trace."""
        canned_report = CritiqueReport(
            accepted=True,
            summary="All formulas and Squeeze Theorem steps verified against DTC.",
            issues=[],
        )
        fake_llm = FakeLlmClient(responses=[canned_report])
        node = create_critic_node(
            fake_llm,
            model="openai/gpt-astra-latest",
            max_tokens=2048,
        )
        state: ConspectState = {
            "lecture": synthetic_lecture,
            "draft_tex": _make_sample_tex(),
            "draft_attempts": 1,
            "critique_history": [],
        }

        update = await node(state)

        assert update["status"] == ConspectStatus.CRITIQUING
        assert update["critique"] == canned_report
        assert update["critique_history"] == [canned_report]
        assert update["execution_trace"] == [NODE_CRITIC]

        assert fake_llm.call_count == 1
        call = fake_llm.last_call
        assert call is not None
        assert call.model == "openai/gpt-astra-latest"
        assert call.temperature == DEFAULT_CRITIC_TEMPERATURE
        assert call.max_tokens == 2048
        assert call.response_model is CritiqueReport
        assert call.system_instruction is not None
        assert "Hallucination Elimination" in call.system_instruction
        assert "   6 | $\\lim_{x \\to 0} \\frac{\\sin x}{x} = 1$." in call.prompt

    @pytest.mark.asyncio
    async def test_flags_formula_error_with_line_level_location(
        self, synthetic_lecture: LectureDTC
    ) -> None:
        """Verify Critic detects formula error with exact 1-based line span and block index."""
        canned_report = CritiqueReport(
            accepted=False,
            summary="Formula mismatch at line 6.",
            issues=[
                CritiqueIssue(
                    block_index=0,
                    line=6,
                    end_line=6,
                    excerpt=r"$\lim_{x \to 0} \frac{\sin x}{x} = -1$.",
                    severity=CritiqueSeverity.ERROR,
                    category="formula",
                    description="DTC Block #0 states the limit is 1, not -1.",
                    suggestion="Replace -1 with 1 on line 6.",
                )
            ],
        )
        fake_llm = FakeLlmClient(responses=[canned_report])
        node = create_critic_node(fake_llm)
        state: ConspectState = {
            "lecture": synthetic_lecture,
            "draft_tex": _make_sample_tex(wrong_limit=True),
            "draft_attempts": 1,
        }

        update = await node(state)

        report: CritiqueReport = update["critique"]
        assert report.accepted is False
        assert len(report.issues) == 1
        assert report.issues[0].line == 6
        assert report.issues[0].end_line == 6
        assert report.issues[0].block_index == 0
        assert report.issues[0].category == "formula"

    @pytest.mark.asyncio
    async def test_empty_draft_rejects_deterministically_without_llm_call(
        self, synthetic_lecture: LectureDTC
    ) -> None:
        """Verify whitespace-only draft is rejected immediately without calling the LLM."""
        fake_llm = FakeLlmClient()
        node = create_critic_node(fake_llm)
        state = create_initial_conspect_state(synthetic_lecture)

        update = await node(state)

        assert fake_llm.call_count == 0
        assert update["status"] == ConspectStatus.CRITIQUING
        assert update["critique"].accepted is False
        assert update["critique"].issues[0].category == "omission"
        assert update["execution_trace"] == [NODE_CRITIC]

    @pytest.mark.asyncio
    async def test_falls_back_to_json_when_parsed_is_none(
        self, synthetic_lecture: LectureDTC
    ) -> None:
        """Verify Critic parses raw JSON content if an adapter returns parsed=None."""
        json_payload = CritiqueReport(
            accepted=True,
            summary="JSON fallback succeeded.",
        ).model_dump_json()
        node = create_critic_node(_RawUnparsedLlmClient(json_payload))
        state: ConspectState = {
            "lecture": synthetic_lecture,
            "draft_tex": _make_sample_tex(),
        }

        update = await node(state)

        assert update["critique"].accepted is True
        assert update["critique"].summary == "JSON fallback succeeded."

    @pytest.mark.asyncio
    @pytest.mark.parametrize("bad_payload", ["", "   ", "not-json"])
    async def test_invalid_unparsed_response_raises_critic_error(
        self, synthetic_lecture: LectureDTC, bad_payload: str
    ) -> None:
        """Verify empty or malformed unparsed response raises CriticError."""
        node = create_critic_node(_RawUnparsedLlmClient(bad_payload))
        state: ConspectState = {
            "lecture": synthetic_lecture,
            "draft_tex": _make_sample_tex(),
        }

        with pytest.raises(CriticError):
            await node(state)

    @pytest.mark.asyncio
    async def test_llm_schema_validation_error_propagates(
        self, synthetic_lecture: LectureDTC
    ) -> None:
        """Verify LlmSchemaValidationError from client propagates untouched."""
        fake_llm = FakeLlmClient(responses=["not-json"])
        node = create_critic_node(fake_llm)
        state: ConspectState = {
            "lecture": synthetic_lecture,
            "draft_tex": _make_sample_tex(),
        }

        with pytest.raises(LlmSchemaValidationError):
            await node(state)

    @pytest.mark.asyncio
    async def test_llm_provider_error_propagates(self, synthetic_lecture: LectureDTC) -> None:
        """Verify upstream LlmProviderError is propagated rather than swallowed."""
        fake_llm = FakeLlmClient(error_to_raise=LlmProviderError("Critic upstream 503"))
        node = create_critic_node(fake_llm)
        state: ConspectState = {
            "lecture": synthetic_lecture,
            "draft_tex": _make_sample_tex(),
        }

        with pytest.raises(LlmProviderError, match="Critic upstream 503"):
            await node(state)

    @pytest.mark.asyncio
    async def test_graph_end_to_end_with_drafting_and_critic_clients(
        self, synthetic_lecture: LectureDTC
    ) -> None:
        """Verify build_conspect_graph wires Drafting and Critic LLM clients end-to-end."""
        bad_draft = _make_sample_tex(wrong_limit=True)
        good_draft = _make_sample_tex(wrong_limit=False)
        reject_report = CritiqueReport(
            accepted=False,
            summary="Limit sign error on line 6.",
            issues=[
                CritiqueIssue(
                    block_index=0,
                    line=6,
                    excerpt=r"$\lim_{x \to 0} \frac{\sin x}{x} = -1$.",
                    severity=CritiqueSeverity.ERROR,
                    category="formula",
                    description="Limit must be 1, not -1.",
                    suggestion="Fix RHS to 1 on line 6.",
                )
            ],
        )
        accept_report = CritiqueReport(
            accepted=True,
            summary="Verified after sign correction.",
            issues=[],
        )

        drafting_llm = FakeLlmClient(responses=[bad_draft, good_draft])
        critic_llm = FakeLlmClient(responses=[reject_report, accept_report])
        fake_compiler = FakeTexCompiler()

        graph = build_conspect_graph(
            llm_client=drafting_llm,
            critic_llm_client=critic_llm,
            tex_compiler=fake_compiler,
            use_memory_checkpointer=True,
        )
        initial_state = create_initial_conspect_state(synthetic_lecture, max_draft_attempts=3)
        config = {"configurable": {"thread_id": "critic-e2e-01"}}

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
        assert len(final_state["critique_history"]) == 2
        assert final_state["critique_history"][0].accepted is False
        assert final_state["critique_history"][1].accepted is True
        assert final_state["draft_tex"] == good_draft
        assert final_state["pdf_bytes"] == MINIMAL_VALID_PDF_BYTES

        # Verify Drafting revision prompt received line-level error location from Critic
        assert drafting_llm.call_count == 2
        assert "Line 6" in drafting_llm.calls[1].prompt
        assert "Limit must be 1, not -1." in drafting_llm.calls[1].prompt

        # Verify Critic second pass received prior critique history
        assert critic_llm.call_count == 2
        assert "Prior Critique History (Verify Resolution)" in critic_llm.calls[1].prompt
