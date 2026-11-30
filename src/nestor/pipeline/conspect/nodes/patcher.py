"""Patching agent node for automated LaTeX compilation error recovery."""

import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

from langchain_core.runnables import RunnableConfig

from nestor.domain.contracts.dtc import LectureDTC
from nestor.pipeline.conspect.nodes.critic import format_numbered_latex
from nestor.pipeline.conspect.nodes.drafting import (
    DraftingError,
    build_canonical_preamble,
    normalize_generated_latex,
)
from nestor.pipeline.conspect.state import ConspectState, ConspectStatus
from nestor.ports.compiler import LatexError
from nestor.ports.llm import LlmClient

logger = logging.getLogger(__name__)

PATCHING_NODE_NAME = "patching"
DEFAULT_PATCHING_TEMPERATURE = 0.0
MAX_COMPILER_LOG_CHARS = 8000

type PatchingNode = Callable[[ConspectState], Awaitable[dict[str, Any]]]


class PatchingError(RuntimeError):
    """Raised when the Patching agent fails to produce a usable LaTeX document."""


def _primary_language(language: str) -> str:
    """Normalize an ISO-639-1 or BCP-47 language tag to its primary subtag."""
    cleaned = language.strip().lower()
    if not cleaned:
        return "en"
    return cleaned.split("-", 1)[0].split("_", 1)[0]


def build_patching_system_prompt(language: str) -> str:
    """Build the system instruction governing surgical Tectonic LaTeX error recovery.

    Args:
        language: Primary lecture language code (e.g. 'ru', 'en').

    Returns:
        Strict system prompt instructing the Patching LLM to repair compilation errors
        without altering verified mathematical content.
    """
    lang = _primary_language(language)
    prose_lang = "Russian" if lang == "ru" else f"the lecture language ('{lang}')"

    return f"""\
You are an expert LaTeX and Tectonic (XeTeX) build-repair engineer.
Your task is to surgically fix LaTeX compilation errors in an academic lecture document written in {prose_lang} using the provided compiler diagnostics and raw engine log.

### 1. Surgical Repair Contract
- Fix ONLY the LaTeX syntax, delimiter, escaping, macro, environment, and package issues causing compilation to fail.
- Preserve all verified mathematical theorems, formulas, proofs, prose, section titles, labels (`\\label`), and cross-references (`\\ref`, `\\eqref`) without changing mathematical meaning.
- Preserve the canonical Tectonic preamble (`fontspec`, `polyglossia`, `amsmath`, `amssymb`, `amsthm`, `mathtools`, `geometry`, `hyperref`, and `\\newtheorem` declarations).

### 2. Common Tectonic / XeTeX Error Fixes
- Remove or replace legacy `pdflatex` encoding packages (`inputenc`, `fontenc`) if accidentally introduced; Tectonic uses native UTF-8 via XeTeX.
- Replace undefined control sequences or unsupported macros with standard `amsmath`/`amssymb`/`mathtools` equivalents.
- Balance unmatched braces `{{...}}`, math delimiters (`$...$`, `\\[...\\]`), and environments (`\\begin{{...}} ... \\end{{...}}`).
- Fix `Missing $ inserted`, `Extra }}, or forgotten $`, and partial-compile math-mode errors by wrapping the entire unwrapped math expression in `$...$` or a display math environment (`\\[...\\]`, `equation`, `align*`). NEVER leave bare subscripts (`_`), superscripts (`^`), or math macros (`\\frac`, `\\dot`, `\\ddot`, `\\mathbb`, `\\lambda`) outside `$...$` or display math environments.
- Escape unescaped LaTeX special characters (`%`, `&`, `_`, `#`, `$`) in non-math prose when they trigger syntax errors outside math mode (do not escape `_` or `^` inside math expressions—wrap the math expression in `$...$` instead).

### 3. Strict Output Rules
- Emit the COMPLETE repaired `.tex` file starting with `\\documentclass` and ending with `\\end{{document}}`.
- Do NOT wrap the output in Markdown code fences (such as ```latex or ```) and do NOT include explanations before or after the LaTeX source.
- Do NOT fabricate new theorems, formulas, or proof steps unrelated to fixing compilation errors.
"""


def format_compiler_diagnostics(
    errors: Sequence[LatexError],
    compiler_log: str = "",
    *,
    max_log_chars: int = MAX_COMPILER_LOG_CHARS,
) -> str:
    """Format structured compiler errors and bounded raw engine log for LLM context.

    Args:
        errors: Structured ``LatexError`` diagnostics extracted by the compiler adapter.
        compiler_log: Complete raw stdout/stderr/log output from the TeX engine.
        max_log_chars: Maximum character budget retained from the tail of ``compiler_log``.

    Returns:
        Formatted diagnostics section suitable for prompt injection.
    """
    sections: list[str] = []

    if errors:
        error_lines = [f"### Structured Compiler Errors ({len(errors)} total)"]
        for idx, err in enumerate(errors, start=1):
            loc = f"Line {err.line}" if err.line is not None else "Line unknown"
            entry = f"{idx}. [{err.kind!s}] ({loc}) {err.message}"
            if err.context:
                entry += f" | Context: {err.context}"
            error_lines.append(entry)
        sections.append("\n".join(error_lines))

    trimmed_log = compiler_log.strip()
    if trimmed_log:
        if max_log_chars > 0 and len(trimmed_log) > max_log_chars:
            trimmed_log = (
                "... [truncated earlier compiler output] ...\n" + trimmed_log[-max_log_chars:]
            )
        sections.append(f"### Raw LaTeX Compiler Output\n{trimmed_log}")

    if not sections:
        return "### Compiler Diagnostics\n(no structured compiler errors or log output provided)"

    return "\n\n".join(sections)


def build_patching_user_prompt(
    lecture: LectureDTC,
    draft_tex: str,
    *,
    compiler_errors: Sequence[LatexError] = (),
    compiler_log: str = "",
    patch_attempt: int = 1,
    max_patch_attempts: int = 3,
    max_log_chars: int = MAX_COMPILER_LOG_CHARS,
) -> str:
    """Build the Patching user prompt with compiler logs and line-numbered LaTeX source.

    Args:
        lecture: Canonical DTC lecture metadata context.
        draft_tex: Current failing LaTeX source document.
        compiler_errors: Structured diagnostics from the failed compilation run.
        compiler_log: Raw TeX/Tectonic stdout/stderr/log output.
        patch_attempt: 1-based index of the current repair attempt.
        max_patch_attempts: Configured maximum patching budget.
        max_log_chars: Maximum character budget retained from ``compiler_log``.

    Returns:
        Formatted user prompt ready for ``LlmClient.generate``.
    """
    meta = lecture.course_metadata
    canonical_preamble = build_canonical_preamble(meta)
    diagnostics = format_compiler_diagnostics(
        compiler_errors,
        compiler_log,
        max_log_chars=max_log_chars,
    )
    numbered_latex = format_numbered_latex(draft_tex)

    metadata_lines = [
        f"- Course ID: {meta.course_id}",
        f"- Course Title: {meta.course_title}",
        f"- Lecture Number: {meta.lecture_number if meta.lecture_number is not None else 'N/A'}",
        f"- Lecture Title: {meta.lecture_title or 'N/A'}",
        f"- Language: {meta.language}",
        f"- Patch Attempt: {patch_attempt} of {max_patch_attempts}",
    ]

    sections = [
        "### Course & Repair Context\n" + "\n".join(metadata_lines),
        "### Reference Canonical Preamble (Tectonic / XeTeX)\n" + canonical_preamble,
        diagnostics,
        f"### Failing Line-Numbered LaTeX Source\n{numbered_latex}",
        (
            "### Repair Task\n"
            "Fix every compilation error reported in the diagnostics and raw compiler output above—"
            "including any `Missing $ inserted` or partial-compile math-mode failures caused by "
            "bare subscripts (`_`), superscripts (`^`), or math macros outside `$...$` or display "
            "math environments—preserving all mathematical content and structure, and output the "
            "complete repaired `.tex` file."
        ),
    ]
    return "\n\n".join(sections)


def create_patching_node(
    llm_client: LlmClient,
    *,
    model: str | None = None,
    temperature: float = DEFAULT_PATCHING_TEMPERATURE,
    max_tokens: int | None = None,
    max_log_chars: int = MAX_COMPILER_LOG_CHARS,
) -> PatchingNode:
    """Create a LangGraph Patching node backed by an LlmClient port.

    Args:
        llm_client: Abstract LLM client used to repair failing LaTeX sources.
        model: Optional model identifier override forwarded to ``llm_client.generate``.
        temperature: Sampling temperature (defaults to 0.0 for deterministic patching).
        max_tokens: Optional completion token cap.
        max_log_chars: Maximum raw compiler log characters injected into prompt context.

    Returns:
        Async node callable compatible with ``ConspectState`` and ``build_conspect_graph``.
    """

    async def patching_node(
        state: ConspectState,
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        configurable = config.get("configurable", {}) if isinstance(config, Mapping) else {}
        effective_model = configurable.get("patcher_model") or model
        raw_temp = configurable.get("patcher_temperature")
        effective_temperature = float(raw_temp) if raw_temp is not None else temperature
        lecture = state["lecture"]
        draft_tex = state.get("draft_tex", "")
        if not draft_tex.strip():
            msg = "Cannot patch an empty LaTeX draft."
            raise PatchingError(msg)

        patch_attempts = state.get("patch_attempts", 0)
        max_patch_attempts = state.get("max_patch_attempts", 3)
        compilation_result = state.get("compilation_result")
        state_errors = state.get("compiler_errors", [])
        effective_errors = (
            list(state_errors)
            if state_errors
            else (list(compilation_result.errors) if compilation_result is not None else [])
        )
        compiler_log = compilation_result.log if compilation_result is not None else ""

        system_instruction = build_patching_system_prompt(lecture.course_metadata.language)
        prompt = build_patching_user_prompt(
            lecture,
            draft_tex,
            compiler_errors=effective_errors,
            compiler_log=compiler_log,
            patch_attempt=patch_attempts + 1,
            max_patch_attempts=max_patch_attempts,
            max_log_chars=max_log_chars,
        )

        logger.info(
            "Running Patching node for course '%s' (attempt #%d/%d, errors=%d, log_chars=%d)",
            lecture.course_metadata.course_id,
            patch_attempts + 1,
            max_patch_attempts,
            len(effective_errors),
            len(compiler_log),
        )

        response = await llm_client.generate(
            prompt,
            system_instruction=system_instruction,
            model=effective_model,
            temperature=effective_temperature,
            max_tokens=max_tokens,
        )

        try:
            patched_tex = normalize_generated_latex(response.content, lecture.course_metadata)
        except DraftingError as err:
            msg = "Patching LLM returned an empty LaTeX completion."
            raise PatchingError(msg) from err

        return {
            "status": ConspectStatus.PATCHING,
            "draft_tex": patched_tex,
            "patch_attempts": patch_attempts + 1,
            "error_message": None,
            "execution_trace": [PATCHING_NODE_NAME],
        }

    return patching_node
