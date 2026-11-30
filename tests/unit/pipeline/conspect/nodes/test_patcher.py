"""Unit and loop tests for the conspect Patching agent node and compile-patch recovery."""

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
from nestor.pipeline.conspect.nodes.patcher import (
    DEFAULT_PATCHING_TEMPERATURE,
    PatchingError,
    build_patching_system_prompt,
    build_patching_user_prompt,
    create_patching_node,
    format_compiler_diagnostics,
)
from nestor.pipeline.conspect.state import (
    ConspectState,
    ConspectStatus,
    CritiqueReport,
    create_initial_conspect_state,
)
from nestor.ports.compiler import CompilationResult, LatexError, LatexErrorKind
from nestor.ports.llm import LlmProviderError


def _make_broken_tex() -> str:
    """Return a LaTeX document containing an undefined command for patching tests."""
    return (
        "\\documentclass[11pt,a4paper]{article}\n"
        "\\usepackage{amsmath,amssymb,amsthm,mathtools}\n"
        "\\begin{document}\n"
        "\\section{First Remarkable Limit}\n"
        "$\\lim_{x \\to 0} \\frac{\\sin x}{x} = \\invalidcmd{1}$.\n"
        "\\end{document}\n"
    )


def _make_fixed_tex() -> str:
    """Return the corrected Tectonic-compilable LaTeX document."""
    return (
        "\\documentclass[11pt,a4paper]{article}\n"
        "\\usepackage{amsmath,amssymb,amsthm,mathtools}\n"
        "\\begin{document}\n"
        "\\section{First Remarkable Limit}\n"
        "$\\lim_{x \\to 0} \\frac{\\sin x}{x} = 1$.\n"
        "\\end{document}\n"
    )


class TestPatcherPromptsAndDiagnostics:
    """Tests for compiler log formatting and Patching prompt construction."""

    def test_build_patching_system_prompt_enforces_surgical_tectonic_rules(self) -> None:
        """Verify system prompt enforces surgical LaTeX repair without content fabrication."""
        prompt = build_patching_system_prompt("ru")

        assert "Russian" in prompt
        assert "Tectonic" in prompt
        assert "Preserve all verified mathematical theorems" in prompt
        assert "Missing $ inserted" in prompt
        assert "bare subscripts (`_`)" in prompt
        assert r"\frac" in prompt
        assert r"\lambda" in prompt
        assert "inputenc" in prompt
        assert "fontenc" in prompt
        assert "Do NOT wrap the output in Markdown code fences" in prompt

    def test_format_compiler_diagnostics_renders_structured_errors_and_raw_log(self) -> None:
        """Verify both parsed LatexError items and raw engine output are formatted."""
        errors = [
            LatexError(
                message="Undefined control sequence.",
                line=5,
                kind=LatexErrorKind.UNDEFINED_CONTROL_SEQUENCE,
                context=r"\invalidcmd{1}",
            )
        ]
        raw_log = "! Undefined control sequence.\nl.5 ...\\invalidcmd{1}.\n"

        formatted = format_compiler_diagnostics(errors, raw_log)

        assert "Structured Compiler Errors (1 total)" in formatted
        assert "[undefined_control_sequence] (Line 5) Undefined control sequence." in formatted
        assert r"Context: \invalidcmd{1}" in formatted
        assert "Raw LaTeX Compiler Output" in formatted
        assert r"l.5 ...\invalidcmd{1}." in formatted

    def test_format_compiler_diagnostics_truncates_oversized_log_preserving_tail(self) -> None:
        """Verify oversized logs retain the tail where TeX failure traces appear."""
        noisy_prefix = "INFO: loading font metrics\n" * 20
        fatal_tail = "! Emergency stop.\nl.42 \\broken"
        raw_log = noisy_prefix + fatal_tail

        formatted = format_compiler_diagnostics([], raw_log, max_log_chars=80)

        assert "... [truncated earlier compiler output] ..." in formatted
        assert fatal_tail in formatted
        assert "INFO: loading font metrics\nINFO: loading font metrics\nINFO:" not in formatted

    def test_format_compiler_diagnostics_empty_inputs_returns_explicit_marker(self) -> None:
        """Verify empty errors and logs produce a clear fallback marker."""
        formatted = format_compiler_diagnostics([], "   ")
        assert "no structured compiler errors or log output provided" in formatted

    def test_build_patching_user_prompt_injects_logs_errors_and_numbered_source(
        self, synthetic_lecture: LectureDTC
    ) -> None:
        """Verify user prompt combines attempt metadata, logs, and line-numbered source."""
        errors = [
            LatexError(
                message="Undefined control sequence.",
                line=5,
                kind=LatexErrorKind.UNDEFINED_CONTROL_SEQUENCE,
                context=r"\invalidcmd",
            )
        ]
        prompt = build_patching_user_prompt(
            synthetic_lecture,
            _make_broken_tex(),
            compiler_errors=errors,
            compiler_log="! Undefined control sequence.\nl.5 \\invalidcmd",
            patch_attempt=2,
            max_patch_attempts=3,
        )

        assert "Patch Attempt: 2 of 3" in prompt
        assert "Reference Canonical Preamble" in prompt
        assert "[undefined_control_sequence] (Line 5)" in prompt
        assert "Raw LaTeX Compiler Output" in prompt
        assert "Failing Line-Numbered LaTeX Source" in prompt
        assert r"   5 | $\lim_{x \to 0} \frac{\sin x}{x} = \invalidcmd{1}$." in prompt


class TestPatcherNodeWithFakeLlmClient:
    """Async unit tests for create_patching_node using FakeLlmClient."""

    @pytest.mark.asyncio
    async def test_patches_failing_latex_and_injects_compiler_logs(
        self, synthetic_lecture: LectureDTC
    ) -> None:
        """Verify patching node injects compiler errors/logs and normalizes repaired LaTeX."""
        fixed_tex = _make_fixed_tex()
        fake_llm = FakeLlmClient(responses=[f"```latex\n{fixed_tex}```"])
        node = create_patching_node(
            fake_llm,
            model="anthropic/claude-sonnet-5.5",
            max_tokens=4096,
        )
        err = LatexError(
            message="Undefined control sequence.",
            line=5,
            kind=LatexErrorKind.UNDEFINED_CONTROL_SEQUENCE,
            context=r"\invalidcmd",
        )
        state: ConspectState = {
            "lecture": synthetic_lecture,
            "status": ConspectStatus.COMPILING,
            "draft_tex": _make_broken_tex(),
            "compilation_result": CompilationResult(
                success=False,
                pdf_bytes=None,
                errors=[err],
                log="! Undefined control sequence.\nl.5 \\invalidcmd\n",
            ),
            "compiler_errors": [err],
            "patch_attempts": 0,
            "max_patch_attempts": 3,
            "error_message": "stale error",
        }

        update = await node(state)

        assert update["status"] == ConspectStatus.PATCHING
        assert update["draft_tex"] == fixed_tex
        assert update["patch_attempts"] == 1
        assert update["error_message"] is None
        assert update["execution_trace"] == [NODE_PATCHING]

        assert fake_llm.call_count == 1
        call = fake_llm.last_call
        assert call is not None
        assert call.model == "anthropic/claude-sonnet-5.5"
        assert call.temperature == DEFAULT_PATCHING_TEMPERATURE
        assert call.max_tokens == 4096
        assert call.response_model is None
        assert call.system_instruction is not None
        assert "build-repair engineer" in call.system_instruction
        assert "[undefined_control_sequence] (Line 5) Undefined control sequence." in call.prompt
        assert r"l.5 \invalidcmd" in call.prompt
        assert r"   5 | $\lim_{x \to 0} \frac{\sin x}{x} = \invalidcmd{1}$." in call.prompt

    @pytest.mark.asyncio
    async def test_falls_back_to_compilation_result_errors_when_state_errors_empty(
        self, synthetic_lecture: LectureDTC
    ) -> None:
        """Verify diagnostics fall back to compilation_result.errors if compiler_errors is empty."""
        fake_llm = FakeLlmClient(responses=[_make_fixed_tex()])
        node = create_patching_node(fake_llm)
        state: ConspectState = {
            "lecture": synthetic_lecture,
            "draft_tex": _make_broken_tex(),
            "compilation_result": CompilationResult(
                success=False,
                pdf_bytes=None,
                errors=[
                    LatexError(
                        message="Missing $ inserted.",
                        line=5,
                        kind=LatexErrorKind.MISSING_DELIMITER,
                    )
                ],
                log="! Missing $ inserted.\nl.5",
            ),
            "compiler_errors": [],
            "patch_attempts": 1,
            "max_patch_attempts": 3,
        }

        update = await node(state)

        assert update["patch_attempts"] == 2
        assert fake_llm.last_call is not None
        assert "[missing_delimiter] (Line 5) Missing $ inserted." in fake_llm.last_call.prompt

    @pytest.mark.asyncio
    async def test_empty_draft_tex_raises_patching_error_without_llm_call(
        self, synthetic_lecture: LectureDTC
    ) -> None:
        """Verify empty draft_tex fails deterministically without calling the LLM."""
        fake_llm = FakeLlmClient(responses=[_make_fixed_tex()])
        node = create_patching_node(fake_llm)
        state = create_initial_conspect_state(synthetic_lecture)

        with pytest.raises(PatchingError, match="empty"):
            await node(state)

        assert fake_llm.call_count == 0

    @pytest.mark.asyncio
    async def test_empty_llm_response_raises_patching_error(
        self, synthetic_lecture: LectureDTC
    ) -> None:
        """Verify whitespace-only LLM completion raises PatchingError."""
        fake_llm = FakeLlmClient(responses=["   \n  "])
        node = create_patching_node(fake_llm)
        state: ConspectState = {
            "lecture": synthetic_lecture,
            "draft_tex": _make_broken_tex(),
        }

        with pytest.raises(PatchingError, match="empty"):
            await node(state)

    @pytest.mark.asyncio
    async def test_llm_provider_error_propagates(self, synthetic_lecture: LectureDTC) -> None:
        """Verify upstream LlmProviderError propagates untouched."""
        fake_llm = FakeLlmClient(error_to_raise=LlmProviderError("Patcher upstream 503"))
        node = create_patching_node(fake_llm)
        state: ConspectState = {
            "lecture": synthetic_lecture,
            "draft_tex": _make_broken_tex(),
        }

        with pytest.raises(LlmProviderError, match="Patcher upstream 503"):
            await node(state)


class TestCompilePatchRecompileLoop:
    """End-to-end tests for compilation failure -> agent patch -> recompile -> valid PDF."""

    @pytest.mark.asyncio
    async def test_compilation_failure_agent_patch_recompile_produces_valid_pdf(
        self, synthetic_lecture: LectureDTC
    ) -> None:
        """Verify full loop recovers from LaTeX compile failure via Patching Agent."""
        broken_tex = _make_broken_tex()
        fixed_tex = _make_fixed_tex()

        drafting_llm = FakeLlmClient(responses=[broken_tex])
        critic_llm = FakeLlmClient(
            responses=[CritiqueReport(accepted=True, summary="Math verified.")]
        )
        patcher_llm = FakeLlmClient(responses=[fixed_tex])

        fake_compiler = FakeTexCompiler()
        fake_compiler.enqueue_syntax_error(
            message="Undefined control sequence.",
            line=5,
            kind=LatexErrorKind.UNDEFINED_CONTROL_SEQUENCE,
            context=r"\invalidcmd{1}",
        )
        fake_compiler.enqueue_result(
            CompilationResult(
                success=True,
                pdf_bytes=MINIMAL_VALID_PDF_BYTES,
                errors=[],
                log="Tectonic compiled patched document cleanly.",
            )
        )

        graph = build_conspect_graph(
            llm_client=drafting_llm,
            critic_llm_client=critic_llm,
            patcher_llm_client=patcher_llm,
            tex_compiler=fake_compiler,
            use_memory_checkpointer=True,
        )
        initial_state = create_initial_conspect_state(synthetic_lecture, max_patch_attempts=3)
        config = {"configurable": {"thread_id": "patch-e2e-01"}}

        final_state = await graph.ainvoke(initial_state, config=config)

        assert final_state["status"] == ConspectStatus.COMPLETED
        assert final_state["execution_trace"] == [
            NODE_DRAFTING,
            NODE_CRITIC,
            NODE_COMPILER,
            NODE_PATCHING,
            NODE_COMPILER,
        ]
        assert final_state["patch_attempts"] == 1
        assert final_state["draft_tex"] == fixed_tex
        assert final_state["pdf_bytes"] == MINIMAL_VALID_PDF_BYTES
        assert final_state["compiler_errors"] == []
        assert final_state["error_message"] is None

        # Verify compiler received broken source first, then patched source on recompile
        assert fake_compiler.call_count == 2
        assert fake_compiler.calls[0].source == broken_tex
        assert fake_compiler.calls[1].source == fixed_tex

        # Verify Patcher received compiler diagnostics and raw log from first compilation
        assert patcher_llm.call_count == 1
        patch_prompt = patcher_llm.calls[0].prompt
        assert "[undefined_control_sequence] (Line 5) Undefined control sequence." in patch_prompt
        assert r"l.5 \invalidcmd{1}" in patch_prompt
        assert "Patch Attempt: 1 of 3" in patch_prompt

    @pytest.mark.asyncio
    async def test_multi_round_patch_loop_recovers_after_two_failures(
        self, synthetic_lecture: LectureDTC
    ) -> None:
        """Verify Patcher can iterate multiple rounds until Tectonic produces valid PDF."""
        v1_broken = _make_broken_tex()
        v2_still_broken = v1_broken.replace(r"\invalidcmd{1}", r"\brokenbrace{1")
        v3_valid = _make_fixed_tex()

        drafting_llm = FakeLlmClient(responses=[v1_broken])
        critic_llm = FakeLlmClient(responses=[CritiqueReport(accepted=True, summary="OK")])
        patcher_llm = FakeLlmClient(responses=[v2_still_broken, v3_valid])

        fake_compiler = FakeTexCompiler()
        fake_compiler.enqueue_syntax_error(
            message="Undefined control sequence.",
            line=5,
            kind=LatexErrorKind.UNDEFINED_CONTROL_SEQUENCE,
            context=r"\invalidcmd{1}",
        )
        fake_compiler.enqueue_syntax_error(
            message="Missing } inserted.",
            line=5,
            kind=LatexErrorKind.MISSING_DELIMITER,
            context=r"\brokenbrace{1",
        )
        fake_compiler.enqueue_result(
            CompilationResult(
                success=True,
                pdf_bytes=MINIMAL_VALID_PDF_BYTES,
                errors=[],
                log="Compiled on 3rd try.",
            )
        )

        graph = build_conspect_graph(
            llm_client=drafting_llm,
            critic_llm_client=critic_llm,
            patcher_llm_client=patcher_llm,
            tex_compiler=fake_compiler,
        )
        initial_state = create_initial_conspect_state(synthetic_lecture, max_patch_attempts=3)

        final_state = await graph.ainvoke(initial_state)

        assert final_state["status"] == ConspectStatus.COMPLETED
        assert final_state["patch_attempts"] == 2
        assert final_state["pdf_bytes"] == MINIMAL_VALID_PDF_BYTES
        assert final_state["execution_trace"] == [
            NODE_DRAFTING,
            NODE_CRITIC,
            NODE_COMPILER,
            NODE_PATCHING,
            NODE_COMPILER,
            NODE_PATCHING,
            NODE_COMPILER,
        ]
        assert fake_compiler.call_count == 3
        assert patcher_llm.call_count == 2
        assert "Patch Attempt: 2 of 3" in patcher_llm.calls[1].prompt
        assert "[missing_delimiter] (Line 5) Missing } inserted." in patcher_llm.calls[1].prompt

    @pytest.mark.asyncio
    async def test_shared_llm_client_wires_patcher_when_dedicated_client_omitted(
        self, synthetic_lecture: LectureDTC
    ) -> None:
        """Verify build_conspect_graph(llm_client=...) falls back to shared LLM for Patcher."""
        broken_tex = _make_broken_tex()
        fixed_tex = _make_fixed_tex()
        critic_json = CritiqueReport(accepted=True, summary="Clean.").model_dump_json()

        shared_llm = FakeLlmClient(responses=[broken_tex, critic_json, fixed_tex])
        fake_compiler = FakeTexCompiler()
        fake_compiler.enqueue_syntax_error(line=5)
        fake_compiler.enqueue_result(
            CompilationResult(success=True, pdf_bytes=MINIMAL_VALID_PDF_BYTES)
        )

        graph = build_conspect_graph(
            llm_client=shared_llm,
            tex_compiler=fake_compiler,
        )
        initial_state = create_initial_conspect_state(synthetic_lecture, max_patch_attempts=2)

        final_state = await graph.ainvoke(initial_state)

        assert shared_llm.call_count == 3
        assert final_state["status"] == ConspectStatus.COMPLETED
        assert final_state["patch_attempts"] == 1
        assert final_state["pdf_bytes"] == MINIMAL_VALID_PDF_BYTES
