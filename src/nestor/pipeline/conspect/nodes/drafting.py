"""Drafting agent node converting DTC lecture blocks into academic LaTeX drafts."""

import logging
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

from langchain_core.runnables import RunnableConfig

from nestor.domain.contracts.dtc import CourseMetadata, DTCBlock, LectureDTC
from nestor.pipeline.conspect.state import ConspectState, ConspectStatus, CritiqueReport
from nestor.ports.llm import LlmClient

logger = logging.getLogger(__name__)

DRAFTING_NODE_NAME = "drafting"
LOW_CONFIDENCE_THRESHOLD = 0.75
DEFAULT_DRAFTING_TEMPERATURE = 0.2

type DraftingNode = Callable[[ConspectState], Awaitable[dict[str, Any]]]

_THEOREM_LABELS: dict[str, dict[str, str]] = {
    "ru": {
        "theorem": "Теорема",
        "lemma": "Лемма",
        "proposition": "Утверждение",
        "corollary": "Следствие",
        "definition": "Определение",
        "example": "Пример",
        "remark": "Замечание",
    },
    "en": {
        "theorem": "Theorem",
        "lemma": "Lemma",
        "proposition": "Proposition",
        "corollary": "Corollary",
        "definition": "Definition",
        "example": "Example",
        "remark": "Remark",
    },
}

_LATEX_SPECIAL_CHARS: dict[str, str] = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}

_MARKDOWN_FENCE_RE = re.compile(
    r"^\s*```(?:latex|tex)?\s*\n?(.*?)\n?```\s*$",
    flags=re.DOTALL | re.IGNORECASE,
)


class DraftingError(RuntimeError):
    """Raised when the Drafting agent fails to produce a usable LaTeX document."""


def _normalize_language(language: str) -> str:
    """Normalize an ISO-639-1 or BCP-47 language tag to its primary subtag."""
    cleaned = language.strip().lower()
    if not cleaned:
        return "en"
    return cleaned.split("-", 1)[0].split("_", 1)[0]


def escape_latex_text(text: str) -> str:
    """Escape LaTeX special characters inside plain-text metadata strings."""
    return "".join(_LATEX_SPECIAL_CHARS.get(ch, ch) for ch in text)


def build_canonical_preamble(metadata: CourseMetadata) -> str:
    """Build the canonical Tectonic-compatible XeLaTeX preamble for a lecture.

    Args:
        metadata: Institutional course and lecture metadata.

    Returns:
        Complete LaTeX preamble from ``\\documentclass`` through ``\\date{...}``.
    """
    lang = _normalize_language(metadata.language)
    labels = _THEOREM_LABELS.get(lang, _THEOREM_LABELS["en"])

    if lang == "ru":
        language_setup = (
            "\\usepackage{fontspec}\n"
            "\\usepackage{polyglossia}\n"
            "\\setdefaultlanguage{russian}\n"
            "\\setotherlanguage{english}\n"
            "\\IfFontExistsTF{CMU Serif}{%\n"
            "    \\setmainfont{CMU Serif}%\n"
            "    \\setsansfont{CMU Sans Serif}%\n"
            "    \\setmonofont{CMU Typewriter Text}%\n"
            "}{%\n"
            "    \\IfFontExistsTF{Times New Roman}{%\n"
            "        \\setmainfont{Times New Roman}%\n"
            "        \\setsansfont{Arial}%\n"
            "        \\setmonofont{Courier New}%\n"
            "    }{%\n"
            "        \\setmainfont{DejaVu Serif}%\n"
            "        \\setsansfont{DejaVu Sans}%\n"
            "        \\setmonofont{DejaVu Sans Mono}%\n"
            "    }%\n"
            "}"
        )
    else:
        language_setup = (
            "\\usepackage{fontspec}\n\\usepackage{polyglossia}\n\\setdefaultlanguage{english}"
        )

    course_title = escape_latex_text(metadata.course_title)
    if metadata.lecture_title:
        lecture_title = escape_latex_text(metadata.lecture_title)
        if metadata.lecture_number is not None:
            full_title = f"{course_title} --- Lecture {metadata.lecture_number}: {lecture_title}"
            if lang == "ru":
                full_title = f"{course_title} --- Лекция {metadata.lecture_number}: {lecture_title}"
        else:
            full_title = f"{course_title} --- {lecture_title}"
    elif metadata.lecture_number is not None:
        full_title = (
            f"{course_title} --- Лекция {metadata.lecture_number}"
            if lang == "ru"
            else f"{course_title} --- Lecture {metadata.lecture_number}"
        )
    else:
        full_title = course_title

    author = escape_latex_text(metadata.lecturer) if metadata.lecturer else ""
    date_str = metadata.recorded_date.isoformat() if metadata.recorded_date else ""

    return (
        "\\documentclass[11pt,a4paper]{article}\n\n"
        "% --- Core math & layout packages (Tectonic / XeTeX native UTF-8) ---\n"
        "\\usepackage{amsmath,amssymb,amsthm,mathtools}\n"
        "\\usepackage{enumitem}\n"
        "\\usepackage{geometry}\n"
        "\\geometry{margin=2.5cm}\n"
        f"{language_setup}\n"
        "\\usepackage[hidelinks]{hyperref}\n\n"
        "% --- Section-scoped equation numbering and academic theorem environments ---\n"
        "\\numberwithin{equation}{section}\n"
        "\\theoremstyle{plain}\n"
        f"\\newtheorem{{theorem}}{{{labels['theorem']}}}[section]\n"
        f"\\newtheorem{{lemma}}[theorem]{{{labels['lemma']}}}\n"
        f"\\newtheorem{{proposition}}[theorem]{{{labels['proposition']}}}\n"
        f"\\newtheorem{{corollary}}[theorem]{{{labels['corollary']}}}\n\n"
        "\\theoremstyle{definition}\n"
        f"\\newtheorem{{definition}}{{{labels['definition']}}}[section]\n"
        f"\\newtheorem*{{example}}{{{labels['example']}}}\n\n"
        "\\theoremstyle{remark}\n"
        f"\\newtheorem*{{remark}}{{{labels['remark']}}}\n\n"
        "% --- Document metadata ---\n"
        f"\\title{{{full_title}}}\n"
        f"\\author{{{author}}}\n"
        f"\\date{{{date_str}}}"
    )


def build_drafting_system_prompt(language: str) -> str:
    """Build the system instruction governing textbook style and Tectonic rules.

    Args:
        language: Primary lecture language code (e.g. 'ru', 'en').

    Returns:
        Detailed system prompt for the Drafting LLM call.
    """
    lang = _normalize_language(language)
    prose_lang = "Russian" if lang == "ru" else f"the lecture language ('{lang}')"

    return f"""\
You are an expert STEM textbook author and academic LaTeX typesetter.
Your task is to transform time-coded lecture blocks (DTC: synchronized blackboard notes and spoken explanations) into a complete, self-contained, Tectonic-compilable LaTeX document written in {prose_lang}.

### 1. Output Contract
- Emit a COMPLETE `.tex` file starting with `\\documentclass[11pt,a4paper]{{article}}` and ending with `\\end{{document}}`.
- Reproduce the canonical preamble blueprint provided in the user prompt verbatim (including packages, `polyglossia`/`fontspec` setup, `\\newtheorem` declarations, and metadata).
- Inside `\\begin{{document}} ... \\end{{document}}`, start with `\\maketitle` and organize the lecture into textbook-grade sections.

### 2. Textbook Chapter Conventions
- Write cohesive, rigorous academic prose rather than a raw transcript or bullet-point list of timestamps.
- Enforce a structured hierarchy: organize topics into `\\section{{...}}` (e.g., rendering as `1 Введение`) and `\\subsection{{...}}` (e.g., rendering as `1.1 Определения`, `1.2 Примеры`). Let LaTeX number sections automatically; do NOT hardcode section numbers inside titles.
- Open with a short introductory paragraph framing the lecture's motivation and main goals, and connect transitions smoothly between definitions, theorems, proofs, and examples.
- Merge spoken clarifications (`Speech`) with blackboard derivations (`Board`) while stripping conversational fillers and keeping consistent mathematical notation throughout.

### 3. Theorem, Proof, and Math Environment Rules
- Use ONLY the canonical `amsthm` environments declared in the preamble: `definition`, `theorem`, `lemma`, `proposition`, `corollary`, `example` (unnumbered), `remark` (unnumbered), and `proof`.
- Format key concepts as `\\begin{{definition}}[Optional Title] ... \\end{{definition}}`, and use `\\begin{{enumerate}}` with `\\item` for multi-condition definitions.
- Assign optional titles when helpful (e.g. `\\begin{{theorem}}[Squeeze Theorem]`) and semantic labels (`\\label{{thm:...}}`, `\\label{{def:...}}`, `\\label{{eq:...}}`) for cross-references via `\\ref` or `\\eqref`.
- Pair every proved statement with `\\begin{{proof}} ... \\end{{proof}}`, preserving all logical hypotheses and steps from the lecture.
- Format inline mathematics with `$...$`. Use `\\begin{{equation}} ... \\end{{equation}}` (numbered as `(1.1)`, `(1.2)`, etc. per section), combined with `\\begin{{cases}}...\\end{{cases}}` for key numbered systems and piecewise formulas. Use `\\[...\\]` for unnumbered intermediate derivations, and `align`, `align*`, or `gather` for multi-line equations.
- Use standard LaTeX math commands (`\\lim`, `\\sin`, `\\cos`, `\\frac`, `\\dot`, `\\ddot`, `\\mathbb`, `\\lambda`, `\\mathrm`, `\\text`) instead of raw Unicode math glyphs.
- Wrap EVERY mathematical variable, expression, subscript, superscript, and math macro in `$...$` or a display math environment.

### 4. Strict Prohibitions (MUST NOT)
- Do NOT emit legacy `pdflatex` encoding packages such as `\\usepackage[utf8]{{inputenc}}`, `\\usepackage[T1]{{fontenc}}`, or `\\usepackage[T2A]{{fontenc}}`. The target compiler is Tectonic (XeTeX-based, native UTF-8).
- Do NOT emit bare subscripts (`_`), superscripts (`^`), or math macros (`\\frac`, `\\dot`, `\\ddot`, `\\mathbb`, `\\lambda`, Greek letters, or math operators) outside `$...$` or display math environments. Even single indexed symbols (`$m_1$`, `$m_2$`, `$x^2$`) and inline formulas (`$F = G \\frac{{m_1 m_2}}{{r^2}}$`) MUST be wrapped in `$...$`; escape non-math literal underscores in prose as `\\_`.
- Do NOT invent custom theorem environments, non-standard macros, or inconsistent heading/theorem styles that diverge from the canonical preamble.
- Do NOT wrap the response in Markdown code fences (such as ```latex or ```) and do NOT add commentary before `\\documentclass` or after `\\end{{document}}`.
- Do NOT fabricate or hallucinate missing formulas, hypotheses, or proof steps not grounded in the DTC blocks. For blocks marked `[LOW CONFIDENCE]`, retain only verifiable statements and add a `% TODO: verify low-confidence block #<index>` comment where details are uncertain.

### 5. Reference Formatting Example (Russian Academic Style)
Follow this layout and environment structure when typesetting Russian lecture notes:
\\section{{Введение}}
\\subsection{{Определения}}
\\begin{{definition}}[Задача Коши]
Пусть задано обыкновенное дифференциальное уравнение первого порядка $y' = f(x, y)$. \\emph{{Задачей Коши}} называется задача нахождения решения $y(x)$, удовлетворяющего следующим условиям:
\\begin{{enumerate}}
    \\item функция $y(x)$ дифференцируема на некотором интервале $I \\ni x_0$;
    \\item для всех $x \\in I$ выполняется система
    \\begin{{equation}}\\label{{eq:cauchy-problem}}
    \\begin{{cases}}
        y'(x) = f(x, y(x)), \\\\
        y(x_0) = y_0.
    \\end{{cases}}
    \\end{{equation}}
\\end{{enumerate}}
\\end{{definition}}

\\begin{{remark}}
Геометрически задача Коши~\\eqref{{eq:cauchy-problem}} означает поиск интегральной кривой, проходящей через заданную точку $(x_0, y_0)$.
\\end{{remark}}

\\subsection{{Примеры}}
\\begin{{example}}
Рассмотрим уравнение $y' = 2x$ при начальном условии $y(0) = 1$. Интегрируя, получаем
\\[
y(x) = \\int 2x\\,dx = x^2 + C, \\qquad 1 = 0^2 + C \\implies C = 1.
\\]
Таким образом, решением задачи Коши является функция $y(x) = x^2 + 1$.
\\end{{example}}
"""


def _format_single_block(block: DTCBlock) -> str:
    """Format an individual DTCBlock for inclusion in the drafting prompt."""
    flags: list[str] = [f"confidence={block.metadata.confidence:.2f}"]
    if block.metadata.has_formula:
        flags.append("has_formula=true")
    if block.metadata.confidence < LOW_CONFIDENCE_THRESHOLD:
        flags.append("LOW CONFIDENCE")

    header = f"[Block #{block.index} | {block.time_range.formatted_range} | {', '.join(flags)}]"
    board = block.board_content.strip() or "(none)"
    speech = block.lector_speech.strip() or "(none)"

    return f"{header}\nBoard: {board}\nSpeech: {speech}"


def format_dtc_blocks_for_prompt(lecture: LectureDTC) -> str:
    """Serialize all chronological DTC blocks in a lecture into prompt text."""
    return "\n\n".join(_format_single_block(block) for block in lecture.blocks)


def _format_prior_critiques_section(prior_critiques: Sequence[CritiqueReport]) -> str:
    """Summarize earlier critique rounds so subsequent revisions avoid regressions."""
    lines: list[str] = ["### Earlier Critique History (Avoid Regressions)"]
    for round_idx, report in enumerate(prior_critiques, start=1):
        lines.append(f"Round #{round_idx}: {report.summary or 'Revision requested.'}")
        for issue in report.issues:
            loc = f"Line {issue.line}" if issue.line is not None else "General"
            lines.append(
                f"  - [{str(issue.severity).upper()}] ({issue.category}, {loc}) {issue.description}"
            )
    return "\n".join(lines)


def _format_critique_section(
    critique: CritiqueReport,
    previous_draft: str,
    *,
    prior_critiques: Sequence[CritiqueReport] | None = None,
) -> str:
    """Format Critic feedback, prior round history, and prior draft for targeted revision."""
    lines: list[str] = []
    if prior_critiques:
        lines.append(_format_prior_critiques_section(prior_critiques))
        lines.append("")

    lines.extend(
        [
            "### Revision Feedback from Critic Agent",
            f"Overall assessment: {critique.summary or 'Revision required.'}",
        ]
    )
    if critique.issues:
        lines.append("Issues to fix:")
        for idx, issue in enumerate(critique.issues, start=1):
            block_ref = (
                f"Block #{issue.block_index}" if issue.block_index is not None else "General"
            )
            context_parts = [issue.category, block_ref]
            if issue.line is not None:
                if issue.end_line is not None and issue.end_line > issue.line:
                    context_parts.append(f"Lines {issue.line}-{issue.end_line}")
                else:
                    context_parts.append(f"Line {issue.line}")
            entry = (
                f"{idx}. [{str(issue.severity).upper()}] ({', '.join(context_parts)}) "
                f"{issue.description}"
            )
            if issue.excerpt:
                entry += f" | Excerpt: {issue.excerpt}"
            if issue.suggestion:
                entry += f" | Suggestion: {issue.suggestion}"
            lines.append(entry)

    if previous_draft.strip():
        lines.append("\nPrevious LaTeX draft to revise:")
        lines.append(previous_draft.strip())

    lines.append(
        "\nInstruction: Produce a revised complete `.tex` document resolving every issue above "
        "while preserving verified formulas, sections, and the canonical preamble."
    )
    return "\n".join(lines)


def build_drafting_user_prompt(
    lecture: LectureDTC,
    *,
    critique: CritiqueReport | None = None,
    previous_draft: str = "",
    prior_critiques: Sequence[CritiqueReport] | None = None,
) -> str:
    """Build the full user prompt containing metadata, preamble blueprint, and DTC blocks.

    Args:
        lecture: Canonical DTC lecture payload.
        critique: Optional unaccepted CritiqueReport triggering a revision pass.
        previous_draft: Prior LaTeX draft used as reference during revision.
        prior_critiques: Optional earlier critique rounds prior to ``critique`` so
            multi-iteration revisions avoid regressing on previously flagged issues.

    Returns:
        Formatted user prompt ready for ``LlmClient.generate``.
    """
    meta = lecture.course_metadata
    canonical_preamble = build_canonical_preamble(meta)
    serialized_blocks = format_dtc_blocks_for_prompt(lecture)

    metadata_lines = [
        f"- Course ID: {meta.course_id}",
        f"- Course Title: {meta.course_title}",
        f"- Lecture Number: {meta.lecture_number if meta.lecture_number is not None else 'N/A'}",
        f"- Lecture Title: {meta.lecture_title or 'N/A'}",
        f"- Lecturer: {meta.lecturer or 'N/A'}",
        f"- Recorded Date: {meta.recorded_date.isoformat() if meta.recorded_date else 'N/A'}",
        f"- Language: {meta.language}",
    ]

    sections: list[str] = [
        "### Course & Lecture Metadata\n" + "\n".join(metadata_lines),
        "### Required Canonical Preamble Blueprint (Tectonic / XeTeX)\n" + canonical_preamble,
        f"### Chronological DTC Lecture Blocks ({len(lecture.blocks)} total)\n{serialized_blocks}",
    ]

    if critique is not None and not critique.accepted:
        sections.append(
            _format_critique_section(
                critique,
                previous_draft,
                prior_critiques=prior_critiques,
            )
        )
    else:
        sections.append(
            "### Generation Task\n"
            "Generate the complete `.tex` document now, following the canonical preamble "
            "blueprint and textbook structural conventions."
        )

    return "\n\n".join(sections)


def normalize_generated_latex(raw_content: str, metadata: CourseMetadata) -> str:
    """Clean LLM output into a complete compilable LaTeX document.

    Strips accidental Markdown fences and stray prose outside ``\\documentclass`` /
    ``\\end{document}``. If the model emitted only body sections without a preamble,
    wraps them in the canonical preamble and document environment as a fallback.

    Args:
        raw_content: Raw string returned by the LLM client.
        metadata: Course metadata used if fallback preamble wrapping is needed.

    Returns:
        Normalized LaTeX document string ending with a trailing newline.

    Raises:
        DraftingError: If the model output is empty after stripping whitespace/fences.
    """
    cleaned = raw_content.strip()
    fence_match = _MARKDOWN_FENCE_RE.match(cleaned)
    if fence_match is not None:
        cleaned = fence_match.group(1).strip()

    if not cleaned:
        msg = "Drafting LLM returned an empty LaTeX completion."
        raise DraftingError(msg)

    docclass_idx = cleaned.find(r"\documentclass")
    if docclass_idx != -1:
        cleaned = cleaned[docclass_idx:]
        end_doc_idx = cleaned.rfind(r"\end{document}")
        if end_doc_idx != -1:
            cleaned = cleaned[: end_doc_idx + len(r"\end{document}")]
        elif r"\begin{document}" in cleaned:
            cleaned = f"{cleaned}\n\\end{{document}}"
        return f"{cleaned.strip()}\n"

    preamble = build_canonical_preamble(metadata)
    return f"{preamble}\n\n\\begin{{document}}\n\\maketitle\n\n{cleaned}\n\n\\end{{document}}\n"


def create_drafting_node(
    llm_client: LlmClient,
    *,
    model: str | None = None,
    temperature: float = DEFAULT_DRAFTING_TEMPERATURE,
    max_tokens: int | None = None,
) -> DraftingNode:
    """Create a LangGraph Drafting node backed by an LlmClient port.

    Args:
        llm_client: Abstract LLM client used to synthesize LaTeX chapters.
        model: Optional model identifier override forwarded to ``llm_client.generate``.
        temperature: Sampling temperature for LaTeX drafting.
        max_tokens: Optional completion token cap.

    Returns:
        Async node callable compatible with ``ConspectState`` and ``build_conspect_graph``.
    """

    async def drafting_node(
        state: ConspectState,
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        configurable = config.get("configurable", {}) if isinstance(config, Mapping) else {}
        effective_model = configurable.get("drafting_model") or model
        raw_temp = configurable.get("drafting_temperature")
        effective_temperature = float(raw_temp) if raw_temp is not None else temperature
        lecture = state["lecture"]
        critique = state.get("critique")
        critique_history = state.get("critique_history", [])
        previous_draft = state.get("draft_tex", "")
        draft_attempts = state.get("draft_attempts", 0)

        active_critique = critique if (critique is not None and not critique.accepted) else None
        is_revision = active_critique is not None
        prior_critiques: list[CritiqueReport] = []
        if active_critique is not None and critique_history:
            prior_critiques = (
                list(critique_history[:-1])
                if critique_history[-1] == active_critique
                else list(critique_history)
            )

        system_instruction = build_drafting_system_prompt(lecture.course_metadata.language)
        prompt = build_drafting_user_prompt(
            lecture,
            critique=active_critique,
            previous_draft=previous_draft,
            prior_critiques=prior_critiques or None,
        )

        logger.info(
            "Running Drafting node for course '%s' (attempt #%d, revision=%s, blocks=%d)",
            lecture.course_metadata.course_id,
            draft_attempts + 1,
            is_revision,
            len(lecture.blocks),
        )

        response = await llm_client.generate(
            prompt,
            system_instruction=system_instruction,
            model=effective_model,
            temperature=effective_temperature,
            max_tokens=max_tokens,
        )

        draft_tex = normalize_generated_latex(response.content, lecture.course_metadata)

        return {
            "status": ConspectStatus.DRAFTING,
            "draft_tex": draft_tex,
            "draft_attempts": draft_attempts + 1,
            "execution_trace": [DRAFTING_NODE_NAME],
        }

    return drafting_node
