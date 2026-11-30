"""Unit tests for the conspect LangGraph topology and MemorySaver checkpointer."""

from typing import Any

import pytest
from langgraph.graph import END

from nestor.adapters.outbound.compiler.fake import MINIMAL_VALID_PDF_BYTES, FakeTexCompiler
from nestor.domain.contracts.dtc import LectureDTC
from nestor.pipeline.conspect.graph import (
    NODE_COMPILER,
    NODE_CRITIC,
    NODE_DRAFTING,
    NODE_PATCHING,
    build_conspect_graph,
    compile_tex_node,
    create_compile_tex_node,
    create_memory_checkpointer,
    route_after_compiler,
    route_after_critic,
    should_continue_drafting,
)
from nestor.pipeline.conspect.state import (
    ConspectState,
    ConspectStatus,
    CritiqueIssue,
    CritiqueReport,
    create_initial_conspect_state,
)
from nestor.ports.compiler import CompilationResult, LatexErrorKind, TexNotFoundError


class TestConspectRouting:
    """Pure unit tests for conditional routing functions."""

    def test_route_after_critic_accepts_to_compiler(self, synthetic_lecture: LectureDTC) -> None:
        """Accepted critique routes directly to compiler."""
        state: ConspectState = {
            "lecture": synthetic_lecture,
            "critique": CritiqueReport(accepted=True, summary="OK"),
            "draft_attempts": 1,
            "max_draft_attempts": 3,
        }
        assert route_after_critic(state) == NODE_COMPILER

    def test_route_after_critic_rejects_within_budget(self, synthetic_lecture: LectureDTC) -> None:
        """Rejected critique with remaining budget routes back to drafting."""
        state: ConspectState = {
            "lecture": synthetic_lecture,
            "critique": CritiqueReport(accepted=False, summary="Fix sign"),
            "draft_attempts": 1,
            "max_draft_attempts": 3,
        }
        assert route_after_critic(state) == NODE_DRAFTING

    def test_route_after_critic_exhausted_budget_proceeds_to_compiler(
        self, synthetic_lecture: LectureDTC
    ) -> None:
        """Rejected critique at max_draft_attempts proceeds best-effort to compiler."""
        state: ConspectState = {
            "lecture": synthetic_lecture,
            "critique": CritiqueReport(accepted=False, summary="Still imperfect"),
            "draft_attempts": 3,
            "max_draft_attempts": 3,
        }
        assert route_after_critic(state) == NODE_COMPILER

    def test_should_continue_drafting_exits_to_compiler_on_approval(
        self, synthetic_lecture: LectureDTC
    ) -> None:
        """Approved critique routes to compiler even at max_draft_attempts."""
        state: ConspectState = {
            "lecture": synthetic_lecture,
            "critique": CritiqueReport(accepted=True, summary="Verified"),
            "draft_attempts": 3,
            "max_draft_attempts": 3,
        }
        assert should_continue_drafting(state) == NODE_COMPILER

    def test_should_continue_drafting_returns_drafting_within_budget(
        self, synthetic_lecture: LectureDTC
    ) -> None:
        """Rejected critique with remaining iterations routes back to drafting."""
        state: ConspectState = {
            "lecture": synthetic_lecture,
            "critique": CritiqueReport(accepted=False, summary="Missing domain"),
            "draft_attempts": 2,
            "max_draft_attempts": 3,
        }
        assert should_continue_drafting(state) == NODE_DRAFTING

    @pytest.mark.parametrize(
        ("draft_attempts", "max_draft_attempts"),
        [(3, 3), (4, 3), (0, 0), (0, -1), (-1, 3)],
    )
    def test_should_continue_drafting_enforces_max_iteration_limit(
        self,
        synthetic_lecture: LectureDTC,
        draft_attempts: int,
        max_draft_attempts: int,
    ) -> None:
        """Exhausted or non-positive iteration budgets exit to compiler without looping."""
        state: ConspectState = {
            "lecture": synthetic_lecture,
            "critique": CritiqueReport(accepted=False, summary="Rejected"),
            "draft_attempts": draft_attempts,
            "max_draft_attempts": max_draft_attempts,
        }
        assert should_continue_drafting(state) == NODE_COMPILER

    def test_should_continue_drafting_handles_missing_critique_with_budget_guard(
        self, synthetic_lecture: LectureDTC
    ) -> None:
        """Missing critique remains bounded by max_draft_attempts."""
        within_budget: ConspectState = {
            "lecture": synthetic_lecture,
            "critique": None,
            "draft_attempts": 1,
            "max_draft_attempts": 2,
        }
        at_limit: ConspectState = {
            "lecture": synthetic_lecture,
            "critique": None,
            "draft_attempts": 2,
            "max_draft_attempts": 2,
        }
        assert should_continue_drafting(within_budget) == NODE_DRAFTING
        assert should_continue_drafting(at_limit) == NODE_COMPILER

    def test_route_after_compiler_success_ends(self, synthetic_lecture: LectureDTC) -> None:
        """Successful compilation terminates the graph."""
        state: ConspectState = {
            "lecture": synthetic_lecture,
            "compilation_result": CompilationResult(success=True, pdf_bytes=b"%PDF"),
            "patch_attempts": 0,
            "max_patch_attempts": 3,
        }
        assert route_after_compiler(state) == END

    def test_route_after_compiler_failure_within_budget_patches(
        self, synthetic_lecture: LectureDTC
    ) -> None:
        """Failed compilation with remaining patch budget routes to patching."""
        state: ConspectState = {
            "lecture": synthetic_lecture,
            "compilation_result": CompilationResult(success=False),
            "patch_attempts": 1,
            "max_patch_attempts": 3,
        }
        assert route_after_compiler(state) == NODE_PATCHING

    def test_route_after_compiler_exhausted_budget_ends(
        self, synthetic_lecture: LectureDTC
    ) -> None:
        """Failed compilation at max_patch_attempts terminates the graph."""
        state: ConspectState = {
            "lecture": synthetic_lecture,
            "compilation_result": CompilationResult(success=False),
            "patch_attempts": 3,
            "max_patch_attempts": 3,
        }
        assert route_after_compiler(state) == END


class TestConspectGraphTopology:
    """Tests verifying graph structure, loops, retry guards, and MemorySaver persistence."""

    def test_graph_structure_contains_expected_nodes_and_edges(self) -> None:
        """Verify the compiled graph exposes all expected nodes and edges."""
        graph = build_conspect_graph()
        drawable = graph.get_graph()

        expected_nodes = {
            "__start__",
            NODE_DRAFTING,
            NODE_CRITIC,
            NODE_COMPILER,
            NODE_PATCHING,
            "__end__",
        }
        assert expected_nodes.issubset(set(drawable.nodes.keys()))

        edge_pairs = {(edge.source, edge.target) for edge in drawable.edges}
        assert ("__start__", NODE_DRAFTING) in edge_pairs
        assert (NODE_DRAFTING, NODE_CRITIC) in edge_pairs
        assert (NODE_CRITIC, NODE_DRAFTING) in edge_pairs
        assert (NODE_CRITIC, NODE_COMPILER) in edge_pairs
        assert (NODE_COMPILER, NODE_PATCHING) in edge_pairs
        assert (NODE_COMPILER, "__end__") in edge_pairs
        assert (NODE_PATCHING, NODE_COMPILER) in edge_pairs

    def test_conflicting_checkpointer_arguments_raise(self) -> None:
        """Verify passing both checkpointer and use_memory_checkpointer=True fails fast."""
        with pytest.raises(ValueError, match="checkpointer"):
            build_conspect_graph(
                checkpointer=create_memory_checkpointer(),
                use_memory_checkpointer=True,
            )

    @pytest.mark.asyncio
    async def test_happy_path_with_memory_checkpointer(self, synthetic_lecture: LectureDTC) -> None:
        """Verify happy path execution and checkpoint persistence via MemorySaver."""
        fake_compiler = FakeTexCompiler()
        graph = build_conspect_graph(
            tex_compiler=fake_compiler,
            use_memory_checkpointer=True,
        )
        initial_state = create_initial_conspect_state(synthetic_lecture)
        config = {"configurable": {"thread_id": "lecture-happy-01"}}

        final_state = await graph.ainvoke(initial_state, config=config)

        assert final_state["status"] == ConspectStatus.COMPLETED
        assert final_state["execution_trace"] == [NODE_DRAFTING, NODE_CRITIC, NODE_COMPILER]
        assert final_state["draft_attempts"] == 1
        assert final_state["patch_attempts"] == 0
        assert final_state["pdf_bytes"] == MINIMAL_VALID_PDF_BYTES
        assert final_state["compiler_errors"] == []
        assert fake_compiler.call_count == 1

        snapshot = await graph.aget_state(config)
        assert snapshot.values["status"] == ConspectStatus.COMPLETED
        assert snapshot.values["lecture"] == synthetic_lecture
        assert snapshot.values["pdf_bytes"] == MINIMAL_VALID_PDF_BYTES

    @pytest.mark.asyncio
    async def test_critic_rejection_loops_back_to_drafting(
        self, synthetic_lecture: LectureDTC
    ) -> None:
        """Verify Critic rejection triggers Drafting revision and accumulates history."""
        critic_calls = 0

        async def revising_critic(state: ConspectState) -> dict[str, Any]:
            nonlocal critic_calls
            critic_calls += 1
            if critic_calls == 1:
                report = CritiqueReport(
                    accepted=False,
                    summary="Proof needs justification.",
                    issues=[
                        CritiqueIssue(
                            block_index=1,
                            category="proof",
                            description="Area comparison missing.",
                        )
                    ],
                )
            else:
                report = CritiqueReport(accepted=True, summary="Verified.")
            return {
                "status": ConspectStatus.CRITIQUING,
                "critique": report,
                "critique_history": [report],
                "execution_trace": [NODE_CRITIC],
            }

        fake_compiler = FakeTexCompiler()
        graph = build_conspect_graph(
            critic_node=revising_critic,
            tex_compiler=fake_compiler,
            use_memory_checkpointer=True,
        )
        initial_state = create_initial_conspect_state(synthetic_lecture, max_draft_attempts=3)
        config = {"configurable": {"thread_id": "lecture-revise-01"}}

        final_state = await graph.ainvoke(initial_state, config=config)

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
        assert final_state["status"] == ConspectStatus.COMPLETED

    @pytest.mark.asyncio
    async def test_critic_respects_max_draft_attempts_guard(
        self, synthetic_lecture: LectureDTC
    ) -> None:
        """Verify persistent Critic rejections stop at max_draft_attempts."""

        def strict_critic(state: ConspectState) -> dict[str, Any]:
            report = CritiqueReport(accepted=False, summary="Never satisfied.")
            return {
                "status": ConspectStatus.CRITIQUING,
                "critique": report,
                "critique_history": [report],
                "execution_trace": [NODE_CRITIC],
            }

        graph = build_conspect_graph(
            critic_node=strict_critic,
            tex_compiler=FakeTexCompiler(),
        )
        initial_state = create_initial_conspect_state(synthetic_lecture, max_draft_attempts=2)

        final_state = await graph.ainvoke(initial_state)

        assert final_state["draft_attempts"] == 2
        assert final_state["execution_trace"] == [
            NODE_DRAFTING,
            NODE_CRITIC,
            NODE_DRAFTING,
            NODE_CRITIC,
            NODE_COMPILER,
        ]
        assert final_state["critique"] is not None
        assert final_state["critique"].accepted is False
        assert final_state["status"] == ConspectStatus.COMPLETED

    @pytest.mark.asyncio
    async def test_compiler_failure_triggers_patching_loop(
        self, synthetic_lecture: LectureDTC
    ) -> None:
        """Verify compilation failure triggers Patching and retries compilation."""
        fake_compiler = FakeTexCompiler()
        fake_compiler.enqueue_syntax_error(message="Undefined control sequence.", line=4)
        fake_compiler.enqueue_result(
            CompilationResult(
                success=True,
                pdf_bytes=MINIMAL_VALID_PDF_BYTES,
                errors=[],
                log="Compiled on second attempt.",
            )
        )

        graph = build_conspect_graph(
            tex_compiler=fake_compiler,
            use_memory_checkpointer=True,
        )
        initial_state = create_initial_conspect_state(synthetic_lecture, max_patch_attempts=3)
        config = {"configurable": {"thread_id": "lecture-patch-01"}}

        final_state = await graph.ainvoke(initial_state, config=config)

        assert final_state["execution_trace"] == [
            NODE_DRAFTING,
            NODE_CRITIC,
            NODE_COMPILER,
            NODE_PATCHING,
            NODE_COMPILER,
        ]
        assert final_state["patch_attempts"] == 1
        assert final_state["status"] == ConspectStatus.COMPLETED
        assert final_state["pdf_bytes"] == MINIMAL_VALID_PDF_BYTES
        assert final_state["compiler_errors"] == []
        assert fake_compiler.call_count == 2

    @pytest.mark.asyncio
    async def test_compiler_failure_respects_max_patch_attempts_guard(
        self, synthetic_lecture: LectureDTC
    ) -> None:
        """Verify unfixable compilation failures terminate cleanly at max_patch_attempts."""
        fake_compiler = FakeTexCompiler()
        for _ in range(5):
            fake_compiler.enqueue_syntax_error(message="Missing $ inserted.", line=12)

        graph = build_conspect_graph(
            tex_compiler=fake_compiler,
            use_memory_checkpointer=True,
        )
        initial_state = create_initial_conspect_state(synthetic_lecture, max_patch_attempts=2)
        config = {"configurable": {"thread_id": "lecture-fail-01"}}

        final_state = await graph.ainvoke(initial_state, config=config)

        assert final_state["execution_trace"] == [
            NODE_DRAFTING,
            NODE_CRITIC,
            NODE_COMPILER,
            NODE_PATCHING,
            NODE_COMPILER,
            NODE_PATCHING,
            NODE_COMPILER,
        ]
        assert final_state["patch_attempts"] == 2
        assert final_state["status"] == ConspectStatus.FAILED
        assert final_state["pdf_bytes"] is None
        assert len(final_state["compiler_errors"]) == 1
        assert final_state["error_message"] is not None
        assert fake_compiler.call_count == 3

    @pytest.mark.asyncio
    async def test_zero_patch_attempts_disables_patching_loop(
        self, synthetic_lecture: LectureDTC
    ) -> None:
        """Verify max_patch_attempts=0 skips patching on compilation failure."""
        fake_compiler = FakeTexCompiler()
        fake_compiler.enqueue_syntax_error()

        graph = build_conspect_graph(tex_compiler=fake_compiler)
        initial_state = create_initial_conspect_state(synthetic_lecture, max_patch_attempts=0)

        final_state = await graph.ainvoke(initial_state)

        assert final_state["execution_trace"] == [NODE_DRAFTING, NODE_CRITIC, NODE_COMPILER]
        assert final_state["patch_attempts"] == 0
        assert final_state["status"] == ConspectStatus.FAILED
        assert fake_compiler.call_count == 1

    @pytest.mark.asyncio
    async def test_memory_checkpointer_isolates_threads(
        self, synthetic_lecture: LectureDTC
    ) -> None:
        """Verify MemorySaver isolates persisted state by thread_id."""
        failing_compiler = FakeTexCompiler()
        failing_compiler.enqueue_syntax_error()

        checkpointer = create_memory_checkpointer()
        graph = build_conspect_graph(
            tex_compiler=failing_compiler,
            checkpointer=checkpointer,
        )

        cfg_fail = {"configurable": {"thread_id": "thread-a"}}
        cfg_ok = {"configurable": {"thread_id": "thread-b"}}

        await graph.ainvoke(
            create_initial_conspect_state(synthetic_lecture, max_patch_attempts=0),
            config=cfg_fail,
        )
        await graph.ainvoke(
            create_initial_conspect_state(synthetic_lecture, max_patch_attempts=0),
            config=cfg_ok,
        )

        snap_fail = await graph.aget_state(cfg_fail)
        snap_ok = await graph.aget_state(cfg_ok)

        assert snap_fail.values["status"] == ConspectStatus.FAILED
        assert snap_ok.values["status"] == ConspectStatus.COMPLETED

    @pytest.mark.asyncio
    async def test_clean_exit_upon_first_pass_approval(self, synthetic_lecture: LectureDTC) -> None:
        """Verify graph exits drafting-critic loop cleanly immediately upon Critic approval."""
        drafting_calls = 0

        async def counting_drafting(state: ConspectState) -> dict[str, Any]:
            nonlocal drafting_calls
            drafting_calls += 1
            return {
                "status": ConspectStatus.DRAFTING,
                "draft_tex": "\\documentclass{article}\\begin{document}OK\\end{document}",
                "draft_attempts": state.get("draft_attempts", 0) + 1,
                "execution_trace": [NODE_DRAFTING],
            }

        async def approving_critic(state: ConspectState) -> dict[str, Any]:
            report = CritiqueReport(accepted=True, summary="Clean on first pass.", issues=[])
            return {
                "status": ConspectStatus.CRITIQUING,
                "critique": report,
                "critique_history": [report],
                "execution_trace": [NODE_CRITIC],
            }

        fake_compiler = FakeTexCompiler()
        graph = build_conspect_graph(
            drafting_node=counting_drafting,
            critic_node=approving_critic,
            tex_compiler=fake_compiler,
        )
        initial_state = create_initial_conspect_state(synthetic_lecture, max_draft_attempts=5)

        final_state = await graph.ainvoke(initial_state)

        assert drafting_calls == 1
        assert final_state["draft_attempts"] == 1
        assert final_state["critique"] is not None
        assert final_state["critique"].accepted is True
        assert final_state["execution_trace"] == [NODE_DRAFTING, NODE_CRITIC, NODE_COMPILER]
        assert final_state["status"] == ConspectStatus.COMPLETED
        assert final_state["pdf_bytes"] == MINIMAL_VALID_PDF_BYTES
        assert fake_compiler.call_count == 1

    @pytest.mark.asyncio
    async def test_clean_exit_upon_approval_after_targeted_revision(
        self, synthetic_lecture: LectureDTC
    ) -> None:
        """Verify Critic feedback reaches Drafting on retry and graph exits cleanly once approved."""
        observed_feedback: list[str | None] = []

        async def feedback_aware_drafting(state: ConspectState) -> dict[str, Any]:
            critique = state.get("critique")
            observed_feedback.append(critique.summary if critique is not None else None)
            attempt = state.get("draft_attempts", 0) + 1
            draft = (
                "\\documentclass{article}\\begin{document}v1_bad\\end{document}"
                if attempt == 1
                else "\\documentclass{article}\\begin{document}v2_fixed\\end{document}"
            )
            return {
                "status": ConspectStatus.DRAFTING,
                "draft_tex": draft,
                "draft_attempts": attempt,
                "execution_trace": [NODE_DRAFTING],
            }

        async def approving_after_fix_critic(state: ConspectState) -> dict[str, Any]:
            if "v1_bad" in state.get("draft_tex", ""):
                report = CritiqueReport(
                    accepted=False,
                    summary="Fix placeholder formula in v1.",
                    issues=[
                        CritiqueIssue(
                            block_index=0,
                            category="formula",
                            description="Replace v1_bad with v2_fixed.",
                        )
                    ],
                )
            else:
                report = CritiqueReport(
                    accepted=True, summary="Approved after revision.", issues=[]
                )
            return {
                "status": ConspectStatus.CRITIQUING,
                "critique": report,
                "critique_history": [report],
                "execution_trace": [NODE_CRITIC],
            }

        fake_compiler = FakeTexCompiler()
        graph = build_conspect_graph(
            drafting_node=feedback_aware_drafting,
            critic_node=approving_after_fix_critic,
            tex_compiler=fake_compiler,
        )
        initial_state = create_initial_conspect_state(synthetic_lecture, max_draft_attempts=4)

        final_state = await graph.ainvoke(initial_state)

        assert observed_feedback == [None, "Fix placeholder formula in v1."]
        assert final_state["draft_attempts"] == 2
        assert final_state["critique"] is not None
        assert final_state["critique"].accepted is True
        assert final_state["execution_trace"] == [
            NODE_DRAFTING,
            NODE_CRITIC,
            NODE_DRAFTING,
            NODE_CRITIC,
            NODE_COMPILER,
        ]
        assert final_state["status"] == ConspectStatus.COMPLETED
        assert final_state["pdf_bytes"] == MINIMAL_VALID_PDF_BYTES
        assert fake_compiler.call_count == 1


class TestCompileTexNode:
    """Direct unit tests for compile_tex_node and create_compile_tex_node."""

    @pytest.mark.asyncio
    async def test_compile_tex_node_returns_completed_on_success(
        self, synthetic_lecture: LectureDTC
    ) -> None:
        """Verify compile_tex_node stores pdf_bytes and clears errors on valid PDF."""
        fake_compiler = FakeTexCompiler()
        node = create_compile_tex_node(
            fake_compiler,
            output_filename="lecture_01.pdf",
            timeout=15.0,
        )
        state: ConspectState = {
            "lecture": synthetic_lecture,
            "draft_tex": "\\documentclass{article}\\begin{document}OK\\end{document}",
            "patch_attempts": 1,
            "max_patch_attempts": 3,
        }

        update = await node(state)

        assert update["status"] == ConspectStatus.COMPLETED
        assert update["pdf_bytes"] == MINIMAL_VALID_PDF_BYTES
        assert update["compiler_errors"] == []
        assert update["error_message"] is None
        assert update["execution_trace"] == [NODE_COMPILER]
        assert fake_compiler.last_call is not None
        assert fake_compiler.last_call.output_filename == "lecture_01.pdf"
        assert fake_compiler.last_call.timeout == 15.0

    @pytest.mark.asyncio
    async def test_compile_tex_node_marks_compiling_when_patch_budget_remains(
        self, synthetic_lecture: LectureDTC
    ) -> None:
        """Verify compile_tex_node exposes structured errors for Patching within budget."""
        fake_compiler = FakeTexCompiler()
        fake_compiler.enqueue_syntax_error(
            message="Missing $ inserted.",
            line=7,
            kind=LatexErrorKind.MISSING_DELIMITER,
        )
        state: ConspectState = {
            "lecture": synthetic_lecture,
            "draft_tex": "\\documentclass{article}\\begin{document}x_1\\end{document}",
            "patch_attempts": 0,
            "max_patch_attempts": 3,
        }

        update = await compile_tex_node(state, tex_compiler=fake_compiler)

        assert update["status"] == ConspectStatus.COMPILING
        assert update["pdf_bytes"] is None
        assert len(update["compiler_errors"]) == 1
        assert update["compiler_errors"][0].line == 7
        assert update["error_message"] is None
        assert update["execution_trace"] == [NODE_COMPILER]

    @pytest.mark.asyncio
    async def test_compile_tex_node_marks_failed_when_patch_budget_exhausted(
        self, synthetic_lecture: LectureDTC
    ) -> None:
        """Verify compile_tex_node sets FAILED and error_message once budget is exhausted."""
        fake_compiler = FakeTexCompiler()
        fake_compiler.enqueue_syntax_error(line=3)
        state: ConspectState = {
            "lecture": synthetic_lecture,
            "draft_tex": "\\documentclass{article}\\begin{document}\\bad\\end{document}",
            "patch_attempts": 2,
            "max_patch_attempts": 2,
        }

        update = await compile_tex_node(state, tex_compiler=fake_compiler)

        assert update["status"] == ConspectStatus.FAILED
        assert update["pdf_bytes"] is None
        assert update["error_message"] == "LaTeX compilation failed after 2 patch attempt(s)."

    @pytest.mark.asyncio
    async def test_compile_tex_node_propagates_missing_binary_error(
        self, synthetic_lecture: LectureDTC
    ) -> None:
        """Verify infrastructure errors such as TexNotFoundError propagate loudly."""
        fake_compiler = FakeTexCompiler(error_to_raise=TexNotFoundError("tectonic missing"))
        state: ConspectState = {
            "lecture": synthetic_lecture,
            "draft_tex": "\\documentclass{article}\\begin{document}OK\\end{document}",
        }

        with pytest.raises(TexNotFoundError, match="tectonic missing"):
            await compile_tex_node(state, tex_compiler=fake_compiler)

    @pytest.mark.asyncio
    async def test_compile_tex_node_stub_mode_handles_empty_and_non_empty_tex(
        self, synthetic_lecture: LectureDTC
    ) -> None:
        """Verify compile_tex_node works directly as a stub node when tex_compiler is None."""
        empty_update = await compile_tex_node(
            create_initial_conspect_state(synthetic_lecture, max_patch_attempts=0)
        )
        assert empty_update["status"] == ConspectStatus.FAILED
        assert empty_update["pdf_bytes"] is None

        ok_update = await compile_tex_node(
            {
                "lecture": synthetic_lecture,
                "draft_tex": "\\documentclass{article}\\begin{document}Hi\\end{document}",
            }
        )
        assert ok_update["status"] == ConspectStatus.COMPLETED
        assert ok_update["pdf_bytes"] == MINIMAL_VALID_PDF_BYTES


class TestConspectGraphInterrupts:
    """Tests for compile-time interrupt_before / interrupt_after and state injection."""

    def test_interrupt_points_require_checkpointer_and_valid_node_names(self) -> None:
        """build_conspect_graph rejects interrupts without checkpointer or unknown nodes."""
        with pytest.raises(ValueError, match="requires a checkpointer"):
            build_conspect_graph(interrupt_before=[NODE_COMPILER])

        with pytest.raises(ValueError, match="Invalid 'interrupt_before'"):
            build_conspect_graph(
                use_memory_checkpointer=True,
                interrupt_before=["nonexistent_node"],
            )

        with pytest.raises(ValueError, match="bare string"):
            build_conspect_graph(
                use_memory_checkpointer=True,
                interrupt_after=NODE_CRITIC,  # type: ignore[arg-type]
            )

    @pytest.mark.asyncio
    async def test_interrupt_before_compiler_pauses_injects_tex_and_resumes(
        self, synthetic_lecture: LectureDTC
    ) -> None:
        """interrupt_before=[NODE_COMPILER] pauses, accepts injected draft_tex, and compiles."""
        fake_compiler = FakeTexCompiler()
        graph = build_conspect_graph(
            tex_compiler=fake_compiler,
            use_memory_checkpointer=True,
            interrupt_before=[NODE_COMPILER],
        )
        config = {"configurable": {"thread_id": "interrupt-before-compiler-1"}}

        paused = await graph.ainvoke(
            create_initial_conspect_state(synthetic_lecture), config=config
        )
        snapshot = await graph.aget_state(config)

        assert snapshot.next == (NODE_COMPILER,)
        assert paused["execution_trace"] == [NODE_DRAFTING, NODE_CRITIC]
        assert fake_compiler.call_count == 0

        injected_tex = "\\documentclass{article}\n\\begin{document}\nInjected Math\n\\end{document}"
        await graph.aupdate_state(config, {"draft_tex": injected_tex})

        resumed = await graph.ainvoke(None, config=config)
        assert resumed["status"] == ConspectStatus.COMPLETED
        assert resumed["draft_tex"] == injected_tex
        assert resumed["pdf_bytes"] == MINIMAL_VALID_PDF_BYTES
        assert resumed["execution_trace"] == [NODE_DRAFTING, NODE_CRITIC, NODE_COMPILER]
        assert fake_compiler.call_count == 1
        assert fake_compiler.last_call is not None
        assert fake_compiler.last_call.source == injected_tex

    @pytest.mark.asyncio
    async def test_interrupt_after_critic_allows_override_as_critic_node(
        self, synthetic_lecture: LectureDTC
    ) -> None:
        """interrupt_after=[NODE_CRITIC] allows human critique override via as_node=NODE_CRITIC."""

        async def rejecting_critic(state: ConspectState) -> dict[str, Any]:
            report = CritiqueReport(
                accepted=False,
                summary="Ambiguous integral limit.",
                issues=[
                    CritiqueIssue(
                        block_index=0,
                        category="formula",
                        description="Unclear upper bound.",
                    )
                ],
            )
            return {
                "status": ConspectStatus.CRITIQUING,
                "critique": report,
                "critique_history": [report],
                "execution_trace": [NODE_CRITIC],
            }

        fake_compiler = FakeTexCompiler()
        graph = build_conspect_graph(
            critic_node=rejecting_critic,
            tex_compiler=fake_compiler,
            use_memory_checkpointer=True,
            interrupt_after=[NODE_CRITIC],
        )
        config = {"configurable": {"thread_id": "interrupt-after-critic-1"}}

        await graph.ainvoke(create_initial_conspect_state(synthetic_lecture), config=config)
        snapshot = await graph.aget_state(config)
        assert snapshot.next == (NODE_DRAFTING,)

        await graph.aupdate_state(
            config,
            {"critique": CritiqueReport(accepted=True, summary="Human verified", issues=[])},
            as_node=NODE_CRITIC,
        )
        rerouted_snapshot = await graph.aget_state(config)
        assert rerouted_snapshot.next == (NODE_COMPILER,)

        resumed = await graph.ainvoke(None, config=config)
        assert resumed["status"] == ConspectStatus.COMPLETED
        assert resumed["execution_trace"] == [NODE_DRAFTING, NODE_CRITIC, NODE_COMPILER]
        assert fake_compiler.call_count == 1
