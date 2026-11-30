"""LangGraph topology and checkpointer wiring for the conspect contour."""

from collections.abc import Awaitable, Callable, Sequence
from typing import Any, Literal

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from psycopg import AsyncConnection
from psycopg.rows import DictRow, dict_row
from psycopg_pool import AsyncConnectionPool

from nestor.core.config.database import to_psycopg_url
from nestor.pipeline.conspect.nodes.critic import create_critic_node
from nestor.pipeline.conspect.nodes.drafting import create_drafting_node
from nestor.pipeline.conspect.nodes.patcher import create_patching_node
from nestor.pipeline.conspect.state import (
    CHECKPOINT_ALLOWED_TYPES,
    ConspectState,
    ConspectStatus,
    CritiqueIssue,
    CritiqueReport,
    CritiqueSeverity,
)
from nestor.ports.compiler import MINIMAL_VALID_PDF_BYTES, CompilationResult, TexCompiler
from nestor.ports.llm import LlmClient

NODE_DRAFTING = "drafting"
NODE_CRITIC = "critic"
NODE_COMPILER = "compiler"
NODE_PATCHING = "patching"

VALID_CONSPECT_NODES: frozenset[str] = frozenset(
    {
        NODE_DRAFTING,
        NODE_CRITIC,
        NODE_COMPILER,
        NODE_PATCHING,
    }
)
DEFAULT_REVIEW_INTERRUPT_BEFORE: tuple[str, ...] = (NODE_COMPILER,)

DEFAULT_MAX_DRAFT_ATTEMPTS = 3
DEFAULT_MAX_PATCH_ATTEMPTS = 3

type ConspectNode = Callable[[ConspectState], Awaitable[dict[str, Any]] | dict[str, Any]]
type InterruptTarget = Sequence[str] | Literal["*"] | None


def normalize_interrupt_points(
    target: InterruptTarget,
    *,
    param_name: str,
) -> list[str] | Literal["*"] | None:
    """Validate and normalize LangGraph ``interrupt_before`` / ``interrupt_after`` targets."""
    if target is None:
        return None
    if isinstance(target, str):
        if target == "*":
            return "*"
        msg = f"'{param_name}' must be a sequence of node names or '*', got bare string {target!r}."
        raise ValueError(msg)

    normalized: list[str] = []
    invalid: list[str] = []
    for node_name in target:
        if node_name not in VALID_CONSPECT_NODES:
            invalid.append(node_name)
        elif node_name not in normalized:
            normalized.append(node_name)

    if invalid:
        valid_list = ", ".join(sorted(VALID_CONSPECT_NODES))
        msg = (
            f"Invalid '{param_name}' node(s): {', '.join(invalid)}. Expected one of: {valid_list}."
        )
        raise ValueError(msg)

    return normalized or None


def create_checkpoint_serde() -> JsonPlusSerializer:
    """Create the canonical JsonPlusSerializer allowing Nestor domain models and enums."""
    return JsonPlusSerializer(allowed_msgpack_modules=CHECKPOINT_ALLOWED_TYPES)


def create_memory_checkpointer() -> MemorySaver:
    """Create an in-memory checkpointer for local development and testing.

    Registers Nestor domain models and enums in JsonPlusSerializer so checkpoint
    round-trips remain clean even when LANGGRAPH_STRICT_MSGPACK is enabled.
    """
    return MemorySaver(serde=create_checkpoint_serde())


def create_psycopg_pool(
    conn_string: str,
    *,
    min_size: int = 1,
    max_size: int = 10,
) -> AsyncConnectionPool[AsyncConnection[DictRow]]:
    """Create an unopened ``AsyncConnectionPool`` configured for LangGraph checkpoints."""
    psycopg_dsn = to_psycopg_url(conn_string)
    return AsyncConnectionPool(
        conninfo=psycopg_dsn,
        min_size=min_size,
        max_size=max_size,
        open=False,
        kwargs={
            "autocommit": True,
            "prepare_threshold": 0,
            "row_factory": dict_row,
        },
    )


def create_postgres_checkpointer(
    pool: AsyncConnectionPool[AsyncConnection[DictRow]],
) -> AsyncPostgresSaver:
    """Create an ``AsyncPostgresSaver`` bound to an ``AsyncConnectionPool``.

    Must be called inside a running asyncio event loop because
    ``AsyncPostgresSaver.__init__`` captures ``asyncio.get_running_loop()``.
    """
    return AsyncPostgresSaver(conn=pool, serde=create_checkpoint_serde())


def should_continue_drafting(state: ConspectState) -> Literal["drafting", "compiler"]:
    """Route after Critic based on acceptance and remaining draft budget.

    Returns ``NODE_COMPILER`` upon Critic approval or once the iteration limit
    (``max_draft_attempts``) is reached, preventing infinite revision loops.
    Returns ``NODE_DRAFTING`` when the draft is rejected within budget.
    """
    critique = state.get("critique")
    if critique is not None and critique.accepted:
        return NODE_COMPILER

    draft_attempts = state.get("draft_attempts", 0)
    max_draft_attempts = state.get("max_draft_attempts", DEFAULT_MAX_DRAFT_ATTEMPTS)
    if max_draft_attempts < 1 or draft_attempts < 0:
        return NODE_COMPILER
    if draft_attempts < max_draft_attempts:
        return NODE_DRAFTING

    # Best-effort fallback: proceed to compilation once the revision budget is exhausted.
    return NODE_COMPILER


# Backwards-compatible alias for callers importing the legacy routing name.
route_after_critic = should_continue_drafting


def route_after_compiler(state: ConspectState) -> Literal["patching", "__end__"]:
    """Route after the Compiler node based on build status and remaining patch budget."""
    compilation_result = state.get("compilation_result")
    if compilation_result is not None and compilation_result.success:
        return END

    patch_attempts = state.get("patch_attempts", 0)
    max_patch_attempts = state.get("max_patch_attempts", DEFAULT_MAX_PATCH_ATTEMPTS)
    if max_patch_attempts <= 0 or patch_attempts < 0:
        return END
    if patch_attempts < max_patch_attempts:
        return NODE_PATCHING

    return END


def _default_drafting_node(state: ConspectState) -> dict[str, Any]:
    """Placeholder Drafting node that produces a minimal LaTeX scaffold from DTC."""
    lecture = state["lecture"]
    title = lecture.course_metadata.lecture_title or lecture.course_metadata.course_title
    body_lines = [block.board_content or block.lector_speech for block in lecture.blocks]
    body = "\n\n".join(line for line in body_lines if line.strip())
    draft_tex = (
        "\\documentclass{article}\n"
        "\\begin{document}\n"
        f"\\section*{{{title}}}\n"
        f"{body}\n"
        "\\end{document}\n"
    )
    return {
        "status": ConspectStatus.DRAFTING,
        "draft_tex": draft_tex,
        "draft_attempts": state.get("draft_attempts", 0) + 1,
        "execution_trace": [NODE_DRAFTING],
    }


def _default_critic_node(state: ConspectState) -> dict[str, Any]:
    """Placeholder Critic node that validates basic draft presence."""
    draft_tex = state.get("draft_tex", "")
    if not draft_tex.strip():
        report = CritiqueReport(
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
    else:
        report = CritiqueReport(
            accepted=True,
            summary="Placeholder critic accepted non-empty draft.",
            issues=[],
        )

    return {
        "status": ConspectStatus.CRITIQUING,
        "critique": report,
        "critique_history": [report],
        "execution_trace": [NODE_CRITIC],
    }


async def compile_tex_node(
    state: ConspectState,
    *,
    tex_compiler: TexCompiler | None = None,
    output_filename: str = "document.pdf",
    timeout: float | None = None,
) -> dict[str, Any]:
    """Compile the current ``draft_tex`` into a PDF and record compiler diagnostics.

    When ``tex_compiler`` is omitted, falls back to a deterministic in-memory stub
    for topology tests. On compilation failure within the remaining patch budget,
    populates ``compilation_result`` and ``compiler_errors`` so the Patching node
    can perform log-guided LaTeX error recovery.
    """
    draft_tex = state.get("draft_tex", "")
    if tex_compiler is not None:
        result = await tex_compiler.compile(
            draft_tex,
            output_filename=output_filename,
            timeout=timeout,
        )
    else:
        has_content = bool(draft_tex.strip())
        result = CompilationResult(
            success=has_content,
            pdf_bytes=MINIMAL_VALID_PDF_BYTES if has_content else None,
            errors=[],
            log="Stub compilation succeeded." if has_content else "Empty TeX source.",
            output_filename=output_filename,
        )

    patch_attempts = state.get("patch_attempts", 0)
    max_patch_attempts = state.get("max_patch_attempts", DEFAULT_MAX_PATCH_ATTEMPTS)
    if result.success:
        status = ConspectStatus.COMPLETED
        error_message = None
    elif max_patch_attempts <= 0 or patch_attempts < 0 or patch_attempts >= max_patch_attempts:
        status = ConspectStatus.FAILED
        error_message = f"LaTeX compilation failed after {patch_attempts} patch attempt(s)."
    else:
        status = ConspectStatus.COMPILING
        error_message = None

    return {
        "status": status,
        "compilation_result": result,
        "pdf_bytes": result.pdf_bytes if result.success else None,
        "compiler_errors": [] if result.success else list(result.errors),
        "error_message": error_message,
        "execution_trace": [NODE_COMPILER],
    }


def create_compile_tex_node(
    tex_compiler: TexCompiler | None = None,
    *,
    output_filename: str = "document.pdf",
    timeout: float | None = None,
) -> ConspectNode:
    """Create a LangGraph Compiler node backed by an optional ``TexCompiler`` port."""

    async def _compile_tex_node(state: ConspectState) -> dict[str, Any]:
        return await compile_tex_node(
            state,
            tex_compiler=tex_compiler,
            output_filename=output_filename,
            timeout=timeout,
        )

    return _compile_tex_node


def _default_patching_node(state: ConspectState) -> dict[str, Any]:
    """Placeholder Patching node that increments patch attempts and preserves draft."""
    return {
        "status": ConspectStatus.PATCHING,
        "draft_tex": state.get("draft_tex", ""),
        "patch_attempts": state.get("patch_attempts", 0) + 1,
        "execution_trace": [NODE_PATCHING],
    }


def build_conspect_graph(
    *,
    drafting_node: ConspectNode | None = None,
    critic_node: ConspectNode | None = None,
    compiler_node: ConspectNode | None = None,
    patching_node: ConspectNode | None = None,
    llm_client: LlmClient | None = None,
    critic_llm_client: LlmClient | None = None,
    patcher_llm_client: LlmClient | None = None,
    tex_compiler: TexCompiler | None = None,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    use_memory_checkpointer: bool = False,
    interrupt_before: InterruptTarget = None,
    interrupt_after: InterruptTarget = None,
) -> CompiledStateGraph[ConspectState, Any, ConspectState, ConspectState]:
    """Construct and compile the conspect generation LangGraph topology.

    Topology:
        START -> drafting -> critic -> [drafting | compiler] -> [patching | END]
        with patching looping back into compiler.

    Args:
        drafting_node: Optional custom Drafting node implementation.
        critic_node: Optional custom Critic node implementation.
        compiler_node: Optional custom Compiler node implementation.
        patching_node: Optional custom Patching node implementation.
        llm_client: Optional LlmClient port used to build default LLM-backed nodes
            when node-specific clients are not specified.
        critic_llm_client: Optional dedicated LlmClient port for the default Critic node.
        patcher_llm_client: Optional dedicated LlmClient port for the default Patching node.
        tex_compiler: Optional TexCompiler port used by ``create_compile_tex_node``.
        checkpointer: Explicit LangGraph checkpointer instance (e.g. PostgresSaver).
        use_memory_checkpointer: When True and checkpointer is None, attaches a new
            MemorySaver configured for local development.
        interrupt_before: Optional node name(s) or ``"*"`` where execution pauses
            before the node runs for Human-in-the-Loop inspection.
        interrupt_after: Optional node name(s) or ``"*"`` where execution pauses
            after the node runs for Human-in-the-Loop inspection.

    Returns:
        Compiled LangGraph StateGraph ready for sync or async invocation.
    """
    if checkpointer is not None and use_memory_checkpointer:
        msg = "Pass either 'checkpointer' or 'use_memory_checkpointer=True', not both."
        raise ValueError(msg)

    normalized_before = normalize_interrupt_points(
        interrupt_before,
        param_name="interrupt_before",
    )
    normalized_after = normalize_interrupt_points(
        interrupt_after,
        param_name="interrupt_after",
    )
    resolved_checkpointer = (
        create_memory_checkpointer() if use_memory_checkpointer else checkpointer
    )
    if (normalized_before is not None or normalized_after is not None) and (
        resolved_checkpointer is None
    ):
        msg = (
            "Configuring 'interrupt_before' or 'interrupt_after' requires a checkpointer "
            "(pass 'checkpointer' or 'use_memory_checkpointer=True')."
        )
        raise ValueError(msg)

    resolved_drafting = (
        drafting_node
        or (create_drafting_node(llm_client) if llm_client is not None else None)
        or _default_drafting_node
    )
    effective_critic_llm = critic_llm_client or llm_client
    resolved_critic = (
        critic_node
        or (create_critic_node(effective_critic_llm) if effective_critic_llm is not None else None)
        or _default_critic_node
    )
    resolved_compiler = compiler_node or create_compile_tex_node(tex_compiler)
    effective_patcher_llm = patcher_llm_client or llm_client
    resolved_patching = (
        patching_node
        or (
            create_patching_node(effective_patcher_llm)
            if effective_patcher_llm is not None
            else None
        )
        or _default_patching_node
    )

    builder: StateGraph[ConspectState, Any, ConspectState, ConspectState] = StateGraph(
        ConspectState
    )
    builder.add_node(NODE_DRAFTING, resolved_drafting)
    builder.add_node(NODE_CRITIC, resolved_critic)
    builder.add_node(NODE_COMPILER, resolved_compiler)
    builder.add_node(NODE_PATCHING, resolved_patching)

    builder.add_edge(START, NODE_DRAFTING)
    builder.add_edge(NODE_DRAFTING, NODE_CRITIC)
    builder.add_conditional_edges(
        NODE_CRITIC,
        should_continue_drafting,
        {
            NODE_DRAFTING: NODE_DRAFTING,
            NODE_COMPILER: NODE_COMPILER,
        },
    )
    builder.add_conditional_edges(
        NODE_COMPILER,
        route_after_compiler,
        {
            NODE_PATCHING: NODE_PATCHING,
            END: END,
        },
    )
    builder.add_edge(NODE_PATCHING, NODE_COMPILER)

    return builder.compile(
        checkpointer=resolved_checkpointer,
        interrupt_before=normalized_before,
        interrupt_after=normalized_after,
    )
