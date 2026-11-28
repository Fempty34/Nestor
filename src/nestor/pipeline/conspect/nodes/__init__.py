"""Agent node implementations for the conspect generation contour."""

from nestor.pipeline.conspect.nodes.drafting import (
    DEFAULT_DRAFTING_TEMPERATURE,
    DRAFTING_NODE_NAME,
    LOW_CONFIDENCE_THRESHOLD,
    DraftingError,
    DraftingNode,
    build_canonical_preamble,
    build_drafting_system_prompt,
    build_drafting_user_prompt,
    create_drafting_node,
    escape_latex_text,
    format_dtc_blocks_for_prompt,
    normalize_generated_latex,
)

__all__ = [
    "DEFAULT_DRAFTING_TEMPERATURE",
    "DRAFTING_NODE_NAME",
    "LOW_CONFIDENCE_THRESHOLD",
    "DraftingError",
    "DraftingNode",
    "build_canonical_preamble",
    "build_drafting_system_prompt",
    "build_drafting_user_prompt",
    "create_drafting_node",
    "escape_latex_text",
    "format_dtc_blocks_for_prompt",
    "normalize_generated_latex",
]
