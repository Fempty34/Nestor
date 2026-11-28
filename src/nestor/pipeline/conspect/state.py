"""Typed state definitions and domain sub-models for the conspect contour."""

import operator
from collections.abc import Sequence
from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Any, NotRequired, Required, Self, TypedDict

from pydantic import BaseModel, ConfigDict, Field, model_validator

from nestor.domain.contracts.dtc import (
    CourseMetadata,
    DTCBlock,
    DTCBlockMetadata,
    LectureDTC,
    TimeRange,
)
from nestor.ports.compiler import CompilationResult, LatexError, LatexErrorKind

DEFAULT_AMBIGUOUS_CONFIDENCE_THRESHOLD = 0.75


class ConspectStatus(StrEnum):
    """Lifecycle stage of a conspect generation run."""

    PENDING = "pending"
    DRAFTING = "drafting"
    CRITIQUING = "critiquing"
    COMPILING = "compiling"
    PATCHING = "patching"
    COMPLETED = "completed"
    FAILED = "failed"


class CritiqueSeverity(StrEnum):
    """Severity level for an issue flagged by the Critic agent."""

    ERROR = "error"
    WARNING = "warning"


class CritiqueIssue(BaseModel):
    """Individual mathematical, structural, or factual defect found in a draft."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    block_index: int | None = Field(
        default=None,
        ge=0,
        description="Optional 0-based DTC block index associated with this issue.",
    )
    line: int | None = Field(
        default=None,
        ge=1,
        description="Optional 1-based start line number in the LaTeX draft.",
    )
    end_line: int | None = Field(
        default=None,
        ge=1,
        description="Optional 1-based end line number for multi-line LaTeX spans.",
    )
    excerpt: str | None = Field(
        default=None,
        description="Optional verbatim LaTeX snippet from the flagged line(s).",
    )
    severity: CritiqueSeverity = Field(
        default=CritiqueSeverity.ERROR,
        description="Whether this issue blocks acceptance or is advisory.",
    )
    category: str = Field(
        min_length=1,
        description="Issue category (e.g. 'formula', 'hallucination', 'logic', 'proof', 'omission').",
    )
    description: str = Field(
        min_length=1,
        description="Detailed explanation of the detected discrepancy or error.",
    )
    suggestion: str | None = Field(
        default=None,
        description="Actionable guidance for the Drafting agent to resolve the issue.",
    )

    @model_validator(mode="after")
    def validate_line_span(self) -> Self:
        """Ensure line-level span bounds are consistent when provided."""
        if self.end_line is not None and self.line is None:
            msg = "end_line requires line to be specified."
            raise ValueError(msg)
        if self.line is not None and self.end_line is not None and self.end_line < self.line:
            msg = f"end_line ({self.end_line}) must be >= line ({self.line})."
            raise ValueError(msg)
        return self


class CritiqueReport(BaseModel):
    """Structured acceptance decision produced by the Critic agent."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    accepted: bool = Field(
        description="Whether the LaTeX draft passed mathematical and factual verification.",
    )
    summary: str = Field(
        default="",
        description="Concise overall assessment of the reviewed draft.",
    )
    issues: list[CritiqueIssue] = Field(
        default_factory=list,
        description="List of identified defects or improvement suggestions.",
    )


class AmbiguousMathSection(BaseModel):
    """Summary of an ambiguous or disputed math DTC block requiring human review."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    block_index: int = Field(ge=0, description="0-based index of the flagged DTC block.")
    time_range: str = Field(description="Formatted lecture timecode for this block.")
    confidence: float = Field(ge=0.0, le=1.0, description="Extraction confidence score.")
    has_formula: bool = Field(description="Whether mathematical formulas were detected visually.")
    board_content: str = Field(default="", description="Extracted blackboard text or LaTeX.")
    lector_speech: str = Field(default="", description="Aligned lecturer transcript.")
    reason: str = Field(min_length=1, description="Why this section was flagged for review.")
    related_issues: list[CritiqueIssue] = Field(
        default_factory=list,
        description="Critic issues referencing this block index.",
    )


class DTCBlockOverride(BaseModel):
    """User-submitted correction for an ambiguous DTC lecture block."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    block_index: int = Field(ge=0, description="0-based index of the DTC block to override.")
    board_content: str | None = Field(
        default=None,
        description="Replacement blackboard content for this block.",
    )
    lector_speech: str | None = Field(
        default=None,
        description="Replacement lecturer speech transcript for this block.",
    )
    confidence: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional explicit confidence override (defaults to 1.0 when verified).",
    )
    has_formula: bool | None = Field(
        default=None,
        description="Optional override for the formula presence flag.",
    )

    @model_validator(mode="after")
    def validate_non_empty_override(self) -> Self:
        """Ensure at least one override attribute is supplied."""
        if (
            self.board_content is None
            and self.lector_speech is None
            and self.confidence is None
            and self.has_formula is None
        ):
            msg = "DTCBlockOverride must specify at least one field to override."
            raise ValueError(msg)
        return self


class HumanOverrideRecord(BaseModel):
    """Immutable audit entry recording a manual HITL override injected into graph state."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    approved: bool = Field(default=True, description="Whether the reviewer approved continuation.")
    edited_tex_applied: bool = Field(
        default=False,
        description="Whether a manual draft_tex replacement was injected.",
    )
    block_indices_overridden: list[int] = Field(
        default_factory=list,
        description="Sorted DTC block indices modified by this override.",
    )
    critique_overridden: bool = Field(
        default=False,
        description="Whether the Critic acceptance decision was manually overridden.",
    )
    comment: str | None = Field(
        default=None,
        description="Optional reviewer note or rationale.",
    )
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(UTC),
        description="UTC timestamp when the override was recorded.",
    )


class ConspectState(TypedDict):
    """LangGraph state schema for the DTC-to-PDF conspect generation contour."""

    lecture: Required[LectureDTC]
    status: NotRequired[ConspectStatus]
    draft_tex: NotRequired[str]
    critique: NotRequired[CritiqueReport | None]
    critique_history: NotRequired[Annotated[list[CritiqueReport], operator.add]]
    compilation_result: NotRequired[CompilationResult | None]
    pdf_bytes: NotRequired[bytes | None]
    compiler_errors: NotRequired[list[LatexError]]
    draft_attempts: NotRequired[int]
    max_draft_attempts: NotRequired[int]
    patch_attempts: NotRequired[int]
    max_patch_attempts: NotRequired[int]
    human_notes: NotRequired[str | None]
    human_overrides: NotRequired[Annotated[list[HumanOverrideRecord], operator.add]]
    error_message: NotRequired[str | None]
    execution_trace: NotRequired[Annotated[list[str], operator.add]]


# State keys permitted for explicit external injection during HITL resumption.
INJECTABLE_STATE_KEYS: frozenset[str] = frozenset(
    {
        "lecture",
        "draft_tex",
        "critique",
        "draft_attempts",
        "max_draft_attempts",
        "patch_attempts",
        "max_patch_attempts",
        "human_notes",
        "human_overrides",
    }
)


# Custom domain and enum types serialized into LangGraph checkpoints.
CHECKPOINT_ALLOWED_TYPES: tuple[type[Any], ...] = (
    LectureDTC,
    CourseMetadata,
    DTCBlock,
    DTCBlockMetadata,
    TimeRange,
    CompilationResult,
    LatexError,
    LatexErrorKind,
    ConspectStatus,
    CritiqueSeverity,
    CritiqueIssue,
    CritiqueReport,
    AmbiguousMathSection,
    DTCBlockOverride,
    HumanOverrideRecord,
)


def extract_ambiguous_math_sections(
    lecture: LectureDTC,
    critique: CritiqueReport | None = None,
    *,
    confidence_threshold: float = DEFAULT_AMBIGUOUS_CONFIDENCE_THRESHOLD,
) -> list[AmbiguousMathSection]:
    """Identify lecture blocks needing manual review due to low confidence or Critic issues."""
    issues_by_block: dict[int, list[CritiqueIssue]] = {}
    if critique is not None:
        for issue in critique.issues:
            if issue.block_index is not None:
                issues_by_block.setdefault(issue.block_index, []).append(issue)

    flagged: list[AmbiguousMathSection] = []
    for block in lecture.blocks:
        related = issues_by_block.get(block.index, [])
        is_low_conf = block.metadata.confidence < confidence_threshold
        if not is_low_conf and not related:
            continue

        reasons: list[str] = []
        if is_low_conf:
            kind = "math block" if block.metadata.has_formula else "block"
            reasons.append(
                f"Low-confidence {kind} ({block.metadata.confidence:.2f} < {confidence_threshold:.2f})"
            )
        if related:
            reasons.append(f"{len(related)} critic issue(s) flagged")

        flagged.append(
            AmbiguousMathSection(
                block_index=block.index,
                time_range=block.time_range.formatted_range,
                confidence=block.metadata.confidence,
                has_formula=block.metadata.has_formula,
                board_content=block.board_content,
                lector_speech=block.lector_speech,
                reason="; ".join(reasons),
                related_issues=related,
            )
        )

    return flagged


def apply_block_overrides(
    lecture: LectureDTC,
    overrides: Sequence[DTCBlockOverride],
    *,
    mark_verified_confidence: float = 1.0,
) -> LectureDTC:
    """Apply validated user overrides to DTC blocks and return an updated ``LectureDTC``."""
    if not overrides:
        return lecture

    by_index: dict[int, DTCBlockOverride] = {}
    max_index = len(lecture.blocks) - 1
    for override in overrides:
        if override.block_index > max_index:
            msg = f"block_index {override.block_index} is out of range (0..{max_index})."
            raise ValueError(msg)
        if override.block_index in by_index:
            msg = f"Duplicate block_index override for block {override.block_index}."
            raise ValueError(msg)
        by_index[override.block_index] = override

    updated_blocks: list[DTCBlock] = []
    for block in lecture.blocks:
        override = by_index.get(block.index)
        if override is None:
            updated_blocks.append(block)
            continue

        new_confidence = (
            override.confidence if override.confidence is not None else mark_verified_confidence
        )
        new_has_formula = (
            override.has_formula if override.has_formula is not None else block.metadata.has_formula
        )
        new_metadata = block.metadata.model_copy(
            update={"confidence": new_confidence, "has_formula": new_has_formula}
        )
        new_block = DTCBlock(
            index=block.index,
            time_range=block.time_range,
            board_content=(
                override.board_content
                if override.board_content is not None
                else block.board_content
            ),
            lector_speech=(
                override.lector_speech
                if override.lector_speech is not None
                else block.lector_speech
            ),
            metadata=new_metadata,
        )
        updated_blocks.append(new_block)

    return lecture.model_copy(update={"blocks": updated_blocks})


def create_initial_conspect_state(
    lecture: LectureDTC,
    *,
    max_draft_attempts: int = 3,
    max_patch_attempts: int = 3,
) -> ConspectState:
    """Create a normalized initial ConspectState for a lecture run.

    Args:
        lecture: Canonical DTC lecture produced by the preprocessing contour.
        max_draft_attempts: Maximum drafting passes permitted (>= 1).
        max_patch_attempts: Maximum compiler patching passes permitted (>= 0).

    Returns:
        Fully initialized ConspectState ready for graph invocation.
    """
    if max_draft_attempts < 1:
        msg = f"max_draft_attempts must be >= 1, got {max_draft_attempts}"
        raise ValueError(msg)
    if max_patch_attempts < 0:
        msg = f"max_patch_attempts must be >= 0, got {max_patch_attempts}"
        raise ValueError(msg)

    return ConspectState(
        lecture=lecture,
        status=ConspectStatus.PENDING,
        draft_tex="",
        critique=None,
        critique_history=[],
        compilation_result=None,
        pdf_bytes=None,
        compiler_errors=[],
        draft_attempts=0,
        max_draft_attempts=max_draft_attempts,
        patch_attempts=0,
        max_patch_attempts=max_patch_attempts,
        human_notes=None,
        human_overrides=[],
        error_message=None,
        execution_trace=[],
    )
