"""Critic agent node for rigorous mathematical validation and hallucination elimination."""

import logging
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

from langchain_core.runnables import RunnableConfig

from nestor.domain.contracts.dtc import LectureDTC
from nestor.pipeline.conspect.nodes.drafting import (
    LOW_CONFIDENCE_THRESHOLD,
    format_dtc_blocks_for_prompt,
)
from nestor.pipeline.conspect.state import (
    ConspectState,
    ConspectStatus,
    CritiqueIssue,
    CritiqueReport,
    CritiqueSeverity,
)
from nestor.ports.llm import LlmClient

logger = logging.getLogger(__name__)

CRITIC_NODE_NAME = "critic"
DEFAULT_CRITIC_TEMPERATURE = 0.0

CRITIC_CATEGORIES: tuple[str, ...] = (
    "formula",
    "hallucination",
    "logic",
    "proof",
    "hypothesis",
    "omission",
    "notation",
    "terminology",
)

_MATH_ENVIRONMENTS: frozenset[str] = frozenset(
    {
        "math",
        "displaymath",
        "equation",
        "equation*",
        "align",
        "align*",
        "flalign",
        "flalign*",
        "eqnarray",
        "eqnarray*",
        "gather",
        "gather*",
        "multline",
        "multline*",
        "cases",
    }
)

_VERBATIM_ENVIRONMENTS: frozenset[str] = frozenset({"verbatim", "lstlisting", "minted"})

_SKIP_TEXT_COMMANDS: frozenset[str] = frozenset(
    {"label", "ref", "eqref", "pageref", "cite", "url", "href", "texttt", "includegraphics"}
)

_MATH_ONLY_MACROS: frozenset[str] = frozenset(
    {
        "frac",
        "dfrac",
        "tfrac",
        "dot",
        "ddot",
        "mathbb",
        "mathcal",
        "mathfrak",
        "mathrm",
        "mathbf",
        "boldsymbol",
        "vec",
        "hat",
        "bar",
        "tilde",
        "sqrt",
        "sum",
        "prod",
        "int",
        "oint",
        "lim",
        "limsup",
        "liminf",
        "sin",
        "cos",
        "tan",
        "log",
        "ln",
        "exp",
        "det",
        "dim",
        "ker",
        "to",
        "mapsto",
        "implies",
        "iff",
        "forall",
        "exists",
        "in",
        "notin",
        "subset",
        "subseteq",
        "cup",
        "cap",
        "times",
        "cdot",
        "pm",
        "mp",
        "leq",
        "geq",
        "neq",
        "approx",
        "equiv",
        "infty",
        "partial",
        "nabla",
        "alpha",
        "beta",
        "gamma",
        "delta",
        "epsilon",
        "varepsilon",
        "zeta",
        "eta",
        "theta",
        "vartheta",
        "iota",
        "kappa",
        "lambda",
        "mu",
        "nu",
        "xi",
        "pi",
        "rho",
        "sigma",
        "tau",
        "upsilon",
        "phi",
        "varphi",
        "chi",
        "psi",
        "omega",
        "Gamma",
        "Delta",
        "Theta",
        "Lambda",
        "Xi",
        "Pi",
        "Sigma",
        "Upsilon",
        "Phi",
        "Psi",
        "Omega",
    }
)

_ENV_TAG_RE = re.compile(r"^\\(begin|end)\{([a-zA-Z*]+)\}")
_CMD_NAME_RE = re.compile(r"^\\([a-zA-Z]+)")

type CriticNode = Callable[[ConspectState], Awaitable[dict[str, Any]]]


class CriticError(RuntimeError):
    """Raised when the Critic agent fails to produce a valid CritiqueReport."""


def format_numbered_latex(draft_tex: str) -> str:
    """Prefix every line of a LaTeX draft with its 1-based line number.

    Args:
        draft_tex: Raw LaTeX source document under review.

    Returns:
        Line-numbered text using ``<line> | <content>`` format, or ``"(empty)"``.
    """
    lines = draft_tex.splitlines()
    if not lines:
        return "(empty)"

    width = max(4, len(str(len(lines))))
    return "\n".join(f"{idx:>{width}} | {line}" for idx, line in enumerate(lines, start=1))


def build_critic_system_prompt(language: str) -> str:
    """Build the adversarial system instruction for mathematical and factual auditing.

    Args:
        language: Primary lecture language code (e.g. 'ru', 'en').

    Returns:
        Strict verification prompt instructing the Critic LLM to emit a
        structured ``CritiqueReport`` with line-level error locations.
    """
    cleaned_lang = language.strip().lower() or "en"
    primary_lang = cleaned_lang.split("-", 1)[0].split("_", 1)[0]
    prose_lang = "Russian" if primary_lang == "ru" else f"the lecture language ('{primary_lang}')"
    categories_list = ", ".join(f"`{cat}`" for cat in CRITIC_CATEGORIES)

    return f"""\
You are an adversarial STEM mathematical reviewer and hallucination auditor.
Your sole responsibility is to verify a generated LaTeX lecture draft (written in {prose_lang}) against the canonical ground-truth DTC (Data by Time Codes) lecture blocks and first-principles mathematics.

### 1. Zero-Tolerance Verification Pillars
1. **Formula Fact-Checking & Symbolic Fidelity**:
   - Audit every equation, inequality, limit, integral, derivative, sum, product, quantifier, domain bound, index, subscript, superscript, sign, and constant against the DTC `Board` and `Speech` streams.
   - Flag sign flips, dropped coefficients, altered limit directions, mismatched variables, wrong integration/summation bounds, or invalid algebraic/analytic manipulations.
2. **Logical Consistency & Proof Rigor**:
   - Verify that every `theorem`, `lemma`, `proposition`, `corollary`, `definition`, and `proof` states all hypotheses/preconditions required by the lecture (e.g. continuity, differentiability, non-zero denominators, domain bounds, convergence).
   - Flag circular reasoning, non-sequiturs, unjustified leaps between proof steps, or conclusions that do not follow from the stated assumptions.
3. **Hallucination Elimination (Strict Grounding)**:
   - Every theorem, formula, definition, numerical value, and proof claim MUST be grounded in the source DTC blocks.
   - Flag ANY fabricated formulas, invented lemmas, ungrounded examples, or extrapolated claims absent from the DTC source.
   - For blocks marked `LOW CONFIDENCE` (confidence < {LOW_CONFIDENCE_THRESHOLD:.2f}), verify that the draft does NOT guess or hallucinate unreadable details; uncertain parts must remain guarded (e.g. `% TODO: verify low-confidence block #<index>`) or omitted.
4. **Completeness, Math-Mode Hygiene & Notation Consistency**:
   - Flag omitted core theorems, definitions, or formulas from high-confidence DTC blocks (`omission`).
   - Flag conflicting notation across sections (e.g. changing variable roles without redefinition).
   - Flag ANY unwrapped math tokens in prose outside `$...$` or display math environments (`\\[...\\]`, `equation`, `align`, `align*`, `gather`)—including bare subscripts (`_`), superscripts (`^`), or math macros (`\\frac`, `\\dot`, `\\ddot`, `\\mathbb`, `\\lambda`, Greek letters)—as `severity="error"` (`category="notation"`) requiring Drafting revision.

### 2. Structured Output & Line-Level Location Contract
Return a structured `CritiqueReport` JSON object in clear technical English:
- `accepted` (boolean): Set `true` ONLY when ZERO blocking `error`-severity issues remain and the draft is mathematically sound and strictly grounded in DTC. Set `false` if ANY formula error, logical flaw, missing hypothesis, hallucination, or critical omission exists.
- `summary` (string): Concise verdict explaining approval or summarizing the blocking defects.
- `issues` (list): Empty when fully clean; otherwise list every defect with:
  - `severity`: `"error"` for any mathematical error, logical gap, hallucination, missing hypothesis, or critical omission; `"warning"` ONLY for minor non-blocking notation or stylistic remarks.
  - `category`: One of {categories_list}.
  - `line`: Exact 1-based start line number from the numbered LaTeX draft (`<line> | ...`) where the defect occurs (`null` only for document-wide omissions without a specific anchor line).
  - `end_line`: Optional 1-based end line number (`>= line`) when the defect spans multiple lines; otherwise `null`.
  - `excerpt`: Verbatim LaTeX snippet copied from the flagged line(s) to pinpoint the defect.
  - `block_index`: Optional 0-based DTC block index (`#index`) associated with the claim, or `null` if global.
  - `description`: Precise contrast between the draft's claim/formula and the DTC ground truth or mathematical requirement.
  - `suggestion`: Concrete, actionable fix the Drafting agent can apply directly.

### 3. Calibration Rules
- Do NOT reject for harmless prose polishing, section ordering, or formatting choices that preserve exact mathematical equivalence and DTC grounding.
- Never invent new mathematics in your `suggestion` that contradicts the DTC blocks; guide the Drafting agent strictly back to verified DTC content and sound reasoning.
"""


def _format_prior_critiques(prior_critiques: Sequence[CritiqueReport]) -> str:
    """Summarize prior critique rounds to check resolution and prevent regressions."""
    lines: list[str] = ["### Prior Critique History (Verify Resolution)"]
    for round_idx, report in enumerate(prior_critiques, start=1):
        verdict = "ACCEPTED" if report.accepted else "REJECTED"
        lines.append(f"Round #{round_idx} [{verdict}]: {report.summary or '(no summary)'}")
        for issue in report.issues:
            loc = f"Line {issue.line}" if issue.line is not None else "Unlocated"
            lines.append(
                f"  - [{str(issue.severity).upper()}] ({issue.category}, {loc}) {issue.description}"
            )
    return "\n".join(lines)


def build_critic_user_prompt(
    lecture: LectureDTC,
    draft_tex: str,
    *,
    prior_critiques: Sequence[CritiqueReport] | None = None,
) -> str:
    """Build the Critic user prompt with ground-truth DTC blocks and line-numbered LaTeX.

    Args:
        lecture: Canonical DTC lecture acting as the ground-truth source.
        draft_tex: Candidate LaTeX source generated by the Drafting node.
        prior_critiques: Optional previous critique rounds for regression checking.

    Returns:
        Formatted user prompt ready for ``LlmClient.generate_structured``.
    """
    meta = lecture.course_metadata
    serialized_blocks = format_dtc_blocks_for_prompt(lecture)
    numbered_latex = format_numbered_latex(draft_tex)

    metadata_lines = [
        f"- Course ID: {meta.course_id}",
        f"- Course Title: {meta.course_title}",
        f"- Lecture Number: {meta.lecture_number if meta.lecture_number is not None else 'N/A'}",
        f"- Lecture Title: {meta.lecture_title or 'N/A'}",
        f"- Language: {meta.language}",
    ]

    sections: list[str] = [
        "### Course & Lecture Metadata\n" + "\n".join(metadata_lines),
        f"### Ground-Truth DTC Lecture Blocks ({len(lecture.blocks)} total)\n{serialized_blocks}",
    ]

    if prior_critiques:
        sections.append(_format_prior_critiques(prior_critiques))

    sections.append(
        f"### Line-Numbered LaTeX Draft Under Review\n{numbered_latex}",
    )
    sections.append(
        "### Verification Task\n"
        "Compare every formula, hypothesis, proof step, and statement in the LaTeX draft against "
        "the DTC blocks above. Cite exact 1-based line numbers (`line`, optional `end_line`) and "
        "`excerpt` for every detected defect."
    )

    return "\n\n".join(sections)


def _skip_braced_group(text: str, start: int) -> int | None:
    """Return index right after a balanced ``{...}`` group starting at ``start``."""
    n = len(text)
    cursor = start
    while cursor < n and text[cursor].isspace():
        cursor += 1
    if cursor >= n or text[cursor] != "{":
        return None
    depth = 0
    while cursor < n:
        ch = text[cursor]
        if ch == "\\" and cursor + 1 < n:
            cursor += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return cursor + 1
        cursor += 1
    return None


def _extract_token_around(line: str, index: int) -> str:
    """Extract a short whitespace-delimited token around ``index`` for diagnostics."""
    start = index
    while start > 0 and not line[start - 1].isspace():
        start -= 1
    end = index + 1
    while end < len(line) and not line[end].isspace():
        end += 1
    return line[start:end]


def detect_unwrapped_math_issues(draft_tex: str) -> list[CritiqueIssue]:
    """Detect bare subscripts, superscripts, and math macros outside math mode.

    Scans the document body (after ``\\begin{document}`` if present) while tracking
    ``$...$``, ``$$...$$``, ``\\(...\\)``, ``\\[...\\]``, and standard math/verbatim
    environments so that any unwrapped math tokens in prose are deterministically
    flagged as ``CritiqueSeverity.ERROR`` requiring Drafting revision.
    """
    if not draft_tex.strip():
        return []

    lines = draft_tex.splitlines()
    has_begin_doc = any("\\begin{document}" in ln for ln in lines)

    in_body = not has_begin_doc
    in_inline_dollar = False
    in_double_dollar = False
    in_inline_parens = False
    in_display_brackets = False
    env_stack: list[str] = []
    issues: list[CritiqueIssue] = []

    for line_num, raw_line in enumerate(lines, start=1):
        if not in_body:
            if "\\begin{document}" in raw_line:
                in_body = True
            continue

        if "\\end{document}" in raw_line:
            break

        if not raw_line.strip():
            in_inline_dollar = False
            continue

        offending_tokens: list[str] = []
        i = 0
        n = len(raw_line)

        while i < n:
            ch = raw_line[i]

            if ch == "%":
                break

            if ch == "\\" and i + 1 < n:
                nxt = raw_line[i + 1]
                if nxt in {"\\", "$", "_", "^", "%", "&", "#", "{", "}"}:
                    i += 2
                    continue
                if nxt == "(" and not (
                    env_stack or in_display_brackets or in_double_dollar or in_inline_dollar
                ):
                    in_inline_parens = True
                    i += 2
                    continue
                if nxt == ")" and in_inline_parens:
                    in_inline_parens = False
                    i += 2
                    continue
                if nxt == "[" and not (
                    env_stack or in_inline_parens or in_double_dollar or in_inline_dollar
                ):
                    in_display_brackets = True
                    i += 2
                    continue
                if nxt == "]" and in_display_brackets:
                    in_display_brackets = False
                    i += 2
                    continue

                env_match = _ENV_TAG_RE.match(raw_line[i:])
                if env_match:
                    tag_kind, env_name = env_match.group(1), env_match.group(2).lower()
                    if env_name in _MATH_ENVIRONMENTS or env_name in _VERBATIM_ENVIRONMENTS:
                        if tag_kind == "begin":
                            env_stack.append(env_name)
                        elif env_stack and env_stack[-1] == env_name:
                            env_stack.pop()
                        elif env_name in env_stack:
                            while env_stack and env_stack.pop() != env_name:
                                pass
                    i += len(env_match.group(0))
                    continue

                in_math_or_verbatim = (
                    bool(env_stack)
                    or in_inline_dollar
                    or in_double_dollar
                    or in_inline_parens
                    or in_display_brackets
                )
                cmd_match = _CMD_NAME_RE.match(raw_line[i:])
                if cmd_match:
                    cmd_name = cmd_match.group(1)
                    after_cmd = i + len(cmd_match.group(0))
                    if not in_math_or_verbatim:
                        if cmd_name in _SKIP_TEXT_COMMANDS:
                            cursor = after_cmd
                            while cursor < n and raw_line[cursor].isspace():
                                cursor += 1
                            if cursor < n and raw_line[cursor] == "[":
                                close_bracket = raw_line.find("]", cursor + 1)
                                if close_bracket != -1:
                                    cursor = close_bracket + 1
                            after_arg = _skip_braced_group(raw_line, cursor)
                            if after_arg is not None:
                                if cmd_name == "href":
                                    after_second = _skip_braced_group(raw_line, after_arg)
                                    if after_second is not None:
                                        after_arg = after_second
                                i = after_arg
                                continue
                        if cmd_name in _MATH_ONLY_MACROS:
                            token = _extract_token_around(raw_line, i)
                            if token not in offending_tokens:
                                offending_tokens.append(token)
                    i = after_cmd
                    continue

                i += 2
                continue

            if ch == "$":
                if i + 1 < n and raw_line[i + 1] == "$":
                    if not (
                        env_stack or in_inline_parens or in_display_brackets or in_inline_dollar
                    ):
                        in_double_dollar = not in_double_dollar
                    i += 2
                    continue
                if not (env_stack or in_inline_parens or in_display_brackets or in_double_dollar):
                    in_inline_dollar = not in_inline_dollar
                i += 1
                continue

            in_math_or_verbatim = (
                bool(env_stack)
                or in_inline_dollar
                or in_double_dollar
                or in_inline_parens
                or in_display_brackets
            )
            if not in_math_or_verbatim and ch in {"_", "^"}:
                token = _extract_token_around(raw_line, i)
                if token not in offending_tokens:
                    offending_tokens.append(token)

            i += 1

        if offending_tokens:
            preview = ", ".join(f"`{tok}`" for tok in offending_tokens[:3])
            issues.append(
                CritiqueIssue(
                    line=line_num,
                    end_line=line_num,
                    excerpt=raw_line.strip(),
                    severity=CritiqueSeverity.ERROR,
                    category="notation",
                    description=(
                        f"Unwrapped math token(s) outside math mode on line {line_num}: {preview}."
                    ),
                    suggestion=(
                        "Wrap the mathematical expression in $...$ (or a display math environment "
                        "such as \\[...\\] or equation), or escape literal underscores with \\_ "
                        "if non-mathematical."
                    ),
                )
            )

    return issues


def normalize_critique_report(report: CritiqueReport, draft_tex: str) -> CritiqueReport:
    """Enforce acceptance invariants and sanitize line-level error locations.

    Ensures:
    - Out-of-range ``line`` / ``end_line`` coordinates are cleared or clamped against
      the actual line count of ``draft_tex``.
    - Any issue with ``CritiqueSeverity.ERROR`` forces ``accepted=False`` even if
      the model mistakenly emitted ``accepted=True``.
    - A rejected report always carries a non-empty summary.
    """
    total_lines = len(draft_tex.splitlines())
    normalized_issues: list[CritiqueIssue] = []

    for issue in report.issues:
        line = issue.line
        end_line = issue.end_line

        if line is not None:
            if total_lines == 0 or line < 1 or line > total_lines:
                logger.warning(
                    "Clearing out-of-bounds critique line=%s (draft has %d lines).",
                    line,
                    total_lines,
                )
                line = None
                end_line = None
            elif end_line is not None:
                if end_line > total_lines:
                    end_line = total_lines
                if end_line < line:
                    end_line = line
        else:
            end_line = None

        excerpt = (
            issue.excerpt.strip() if issue.excerpt is not None and issue.excerpt.strip() else None
        )

        normalized_issues.append(
            CritiqueIssue(
                block_index=issue.block_index,
                line=line,
                end_line=end_line,
                excerpt=excerpt,
                severity=issue.severity,
                category=issue.category,
                description=issue.description,
                suggestion=issue.suggestion,
            )
        )

    existing_error_lines = {
        issue.line
        for issue in normalized_issues
        if issue.severity == CritiqueSeverity.ERROR and issue.line is not None
    }
    for math_issue in detect_unwrapped_math_issues(draft_tex):
        if math_issue.line not in existing_error_lines:
            normalized_issues.append(math_issue)
            if math_issue.line is not None:
                existing_error_lines.add(math_issue.line)

    has_blocking_error = any(
        issue.severity == CritiqueSeverity.ERROR for issue in normalized_issues
    )
    accepted = False if has_blocking_error else report.accepted

    summary = report.summary.strip()
    if not summary:
        summary = (
            "Verification passed."
            if accepted
            else "Mathematical or factual defects detected in draft."
        )

    return CritiqueReport(
        accepted=accepted,
        summary=summary,
        issues=normalized_issues,
    )


def create_critic_node(
    llm_client: LlmClient,
    *,
    model: str | None = None,
    temperature: float = DEFAULT_CRITIC_TEMPERATURE,
    max_tokens: int | None = None,
) -> CriticNode:
    """Create a LangGraph Critic node backed by an LlmClient port.

    Args:
        llm_client: Abstract LLM client supporting structured ``CritiqueReport`` output.
        model: Optional model identifier override forwarded to ``llm_client.generate_structured``.
        temperature: Sampling temperature (defaults to 0.0 for deterministic verification).
        max_tokens: Optional completion token cap.

    Returns:
        Async node callable compatible with ``ConspectState`` and ``build_conspect_graph``.
    """

    async def critic_node(
        state: ConspectState,
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        configurable = config.get("configurable", {}) if isinstance(config, Mapping) else {}
        effective_model = configurable.get("critic_model") or model
        raw_temp = configurable.get("critic_temperature")
        effective_temperature = float(raw_temp) if raw_temp is not None else temperature
        lecture = state["lecture"]
        draft_tex = state.get("draft_tex", "")
        prior_critiques = state.get("critique_history", [])
        draft_attempts = state.get("draft_attempts", 0)

        if not draft_tex.strip():
            empty_report = CritiqueReport(
                accepted=False,
                summary="Draft LaTeX source is empty.",
                issues=[
                    CritiqueIssue(
                        severity=CritiqueSeverity.ERROR,
                        category="omission",
                        description="Drafting node produced an empty LaTeX document.",
                        suggestion="Generate a non-empty LaTeX document from the DTC blocks.",
                    )
                ],
            )
            return {
                "status": ConspectStatus.CRITIQUING,
                "critique": empty_report,
                "critique_history": [empty_report],
                "execution_trace": [CRITIC_NODE_NAME],
            }

        system_instruction = build_critic_system_prompt(lecture.course_metadata.language)
        prompt = build_critic_user_prompt(
            lecture,
            draft_tex,
            prior_critiques=prior_critiques,
        )

        logger.info(
            "Running Critic node for course '%s' (draft_attempt=%d, lines=%d, blocks=%d)",
            lecture.course_metadata.course_id,
            draft_attempts,
            len(draft_tex.splitlines()),
            len(lecture.blocks),
        )

        response = await llm_client.generate_structured(
            prompt,
            CritiqueReport,
            system_instruction=system_instruction,
            model=effective_model,
            temperature=effective_temperature,
            max_tokens=max_tokens,
        )

        if response.parsed is not None:
            raw_report = response.parsed
        else:
            raw_content = response.content.strip()
            if not raw_content:
                msg = "Critic LLM returned an empty structured response."
                raise CriticError(msg)
            try:
                raw_report = CritiqueReport.model_validate_json(raw_content)
            except Exception as err:
                msg = f"Critic LLM returned invalid CritiqueReport payload: {err}"
                raise CriticError(msg) from err

        report = normalize_critique_report(raw_report, draft_tex)

        return {
            "status": ConspectStatus.CRITIQUING,
            "critique": report,
            "critique_history": [report],
            "execution_trace": [CRITIC_NODE_NAME],
        }

    return critic_node
