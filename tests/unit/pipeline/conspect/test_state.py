"""Unit tests for ConspectState and conspect domain sub-models."""

import pytest
from pydantic import ValidationError

from nestor.domain.contracts.dtc import (
    CourseMetadata,
    DTCBlock,
    DTCBlockMetadata,
    LectureDTC,
    TimeRange,
)
from nestor.pipeline.conspect.state import (
    CHECKPOINT_ALLOWED_TYPES,
    AmbiguousMathSection,
    ConspectStatus,
    CritiqueIssue,
    CritiqueReport,
    CritiqueSeverity,
    DTCBlockOverride,
    HumanOverrideRecord,
    apply_block_overrides,
    create_initial_conspect_state,
    extract_ambiguous_math_sections,
)
from nestor.ports.compiler import CompilationResult


class TestCreateInitialConspectState:
    """Tests for ConspectState initialization helper."""

    def test_defaults(self, synthetic_lecture: LectureDTC) -> None:
        """Verify all initial fields and default budgets are populated."""
        state = create_initial_conspect_state(synthetic_lecture)

        assert state["lecture"] == synthetic_lecture
        assert state["status"] == ConspectStatus.PENDING
        assert state["draft_tex"] == ""
        assert state["critique"] is None
        assert state["critique_history"] == []
        assert state["compilation_result"] is None
        assert state["pdf_bytes"] is None
        assert state["compiler_errors"] == []
        assert state["draft_attempts"] == 0
        assert state["max_draft_attempts"] == 3
        assert state["patch_attempts"] == 0
        assert state["max_patch_attempts"] == 3
        assert state["error_message"] is None
        assert state["execution_trace"] == []

    def test_custom_budgets(self, synthetic_lecture: LectureDTC) -> None:
        """Verify custom retry budgets including zero patch attempts are accepted."""
        state = create_initial_conspect_state(
            synthetic_lecture,
            max_draft_attempts=5,
            max_patch_attempts=0,
        )

        assert state["max_draft_attempts"] == 5
        assert state["max_patch_attempts"] == 0

    @pytest.mark.parametrize("bad_draft_attempts", [0, -1])
    def test_invalid_max_draft_attempts_raises(
        self, synthetic_lecture: LectureDTC, bad_draft_attempts: int
    ) -> None:
        """Verify max_draft_attempts < 1 is rejected."""
        with pytest.raises(ValueError, match="max_draft_attempts"):
            create_initial_conspect_state(synthetic_lecture, max_draft_attempts=bad_draft_attempts)

    def test_invalid_max_patch_attempts_raises(self, synthetic_lecture: LectureDTC) -> None:
        """Verify negative max_patch_attempts is rejected."""
        with pytest.raises(ValueError, match="max_patch_attempts"):
            create_initial_conspect_state(synthetic_lecture, max_patch_attempts=-1)


class TestCritiqueModels:
    """Tests for CritiqueIssue and CritiqueReport validation."""

    def test_critique_report_valid_and_frozen(self) -> None:
        """Verify valid CritiqueReport construction and immutability."""
        issue = CritiqueIssue(
            block_index=0,
            line=12,
            end_line=14,
            excerpt=r"\lim_{x \to 0} \frac{\sin x}{x} = 0",
            severity=CritiqueSeverity.ERROR,
            category="formula",
            description="Missing limit condition in proof step.",
            suggestion="Add x -> 0 qualification.",
        )
        report = CritiqueReport(
            accepted=False,
            summary="Formula condition incomplete.",
            issues=[issue],
        )

        assert report.accepted is False
        assert len(report.issues) == 1
        assert report.issues[0].category == "formula"
        assert report.issues[0].line == 12
        assert report.issues[0].end_line == 14
        assert report.issues[0].excerpt == r"\lim_{x \to 0} \frac{\sin x}{x} = 0"

        with pytest.raises(ValidationError):
            report.accepted = True  # type: ignore[misc]

    def test_critique_issue_rejects_invalid_line_spans(self) -> None:
        """Verify invalid 1-based line numbers and inverted spans are rejected."""
        with pytest.raises(ValidationError):
            CritiqueIssue(category="formula", description="Bad line.", line=0)

        with pytest.raises(ValidationError):
            CritiqueIssue(category="formula", description="Orphan end_line.", end_line=5)

        with pytest.raises(ValidationError):
            CritiqueIssue(category="formula", description="Inverted span.", line=10, end_line=8)

    def test_critique_issue_forbids_extra_fields(self) -> None:
        """Verify extra fields are forbidden on CritiqueIssue."""
        with pytest.raises(ValidationError):
            CritiqueIssue(
                category="proof",
                description="Step skipped.",
                unknown_field="unexpected",  # type: ignore[call-arg]
            )

    def test_checkpoint_allowlist_contains_core_models(self) -> None:
        """Verify checkpoint serializer allowlist registers key domain contracts."""
        assert LectureDTC in CHECKPOINT_ALLOWED_TYPES
        assert CompilationResult in CHECKPOINT_ALLOWED_TYPES
        assert CritiqueReport in CHECKPOINT_ALLOWED_TYPES
        assert ConspectStatus in CHECKPOINT_ALLOWED_TYPES
        assert HumanOverrideRecord in CHECKPOINT_ALLOWED_TYPES
        assert AmbiguousMathSection in CHECKPOINT_ALLOWED_TYPES
        assert DTCBlockOverride in CHECKPOINT_ALLOWED_TYPES


class TestAmbiguousMathAndOverrides:
    """Tests for ambiguous math section extraction and DTC block overrides."""

    def test_extract_ambiguous_math_sections_flags_low_conf_and_critic_blocks(
        self, sample_course_metadata: CourseMetadata
    ) -> None:
        """Flags blocks below threshold or referenced by Critic issues without duplication."""
        lecture = LectureDTC(
            course_metadata=sample_course_metadata,
            blocks=[
                DTCBlock(
                    index=0,
                    time_range=TimeRange(start=0.0, end=10.0),
                    board_content=r"f(x) = x^2",
                    metadata=DTCBlockMetadata(confidence=0.95, has_formula=True),
                ),
                DTCBlock(
                    index=1,
                    time_range=TimeRange(start=10.0, end=20.0),
                    board_content=r"\int_0^? e^{-x^2} dx",
                    metadata=DTCBlockMetadata(confidence=0.52, has_formula=True),
                ),
                DTCBlock(
                    index=2,
                    time_range=TimeRange(start=20.0, end=30.0),
                    board_content=r"\lim_{n\to\infty} a_n = L",
                    metadata=DTCBlockMetadata(confidence=0.88, has_formula=True),
                ),
            ],
        )
        critique = CritiqueReport(
            accepted=False,
            summary="Check block 1 and 2",
            issues=[
                CritiqueIssue(
                    block_index=1,
                    category="formula",
                    description="Upper integration limit is illegible.",
                ),
                CritiqueIssue(
                    block_index=2,
                    category="hypothesis",
                    description="Monotonicity assumption omitted.",
                ),
            ],
        )

        sections = extract_ambiguous_math_sections(lecture, critique, confidence_threshold=0.75)
        assert [section.block_index for section in sections] == [1, 2]
        assert "Low-confidence math block" in sections[0].reason
        assert "1 critic issue(s) flagged" in sections[0].reason
        assert len(sections[0].related_issues) == 1
        assert "1 critic issue(s) flagged" in sections[1].reason

    def test_apply_block_overrides_updates_target_and_validates_bounds(
        self, synthetic_lecture: LectureDTC
    ) -> None:
        """Applies targeted block overrides immutably and rejects invalid indices."""
        updated = apply_block_overrides(
            synthetic_lecture,
            [DTCBlockOverride(block_index=0, board_content=r"\int_0^\infty e^{-x^2} dx")],
        )
        assert updated.blocks[0].board_content == r"\int_0^\infty e^{-x^2} dx"
        assert updated.blocks[0].metadata.confidence == 1.0
        assert updated.blocks[0].lector_speech == synthetic_lecture.blocks[0].lector_speech

        with pytest.raises(ValidationError):
            DTCBlockOverride(block_index=0)

        with pytest.raises(ValueError, match="out of range"):
            apply_block_overrides(
                synthetic_lecture,
                [DTCBlockOverride(block_index=99, board_content="bad")],
            )

        with pytest.raises(ValueError, match="Duplicate block_index"):
            apply_block_overrides(
                synthetic_lecture,
                [
                    DTCBlockOverride(block_index=0, board_content="a"),
                    DTCBlockOverride(block_index=0, board_content="b"),
                ],
            )
