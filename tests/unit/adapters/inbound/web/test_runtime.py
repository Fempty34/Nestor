"""Unit tests for web runtime orchestrator wiring in production mode."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from nestor.adapters.inbound.web.broadcaster import EventBroadcaster
from nestor.adapters.inbound.web.runtime import (
    _LazyOpenRouterLlmClient,
    build_orchestrator_for_settings,
    resolve_compiler_mode,
)
from nestor.adapters.inbound.web.settings import Environment, PipelineMode, WebServerSettings
from nestor.adapters.outbound.compiler.tectonic import TectonicCompiler
from nestor.domain.contracts.dtc import (
    CourseMetadata,
    DTCBlock,
    DTCBlockMetadata,
    LectureDTC,
    TimeRange,
)
from nestor.pipeline.conspect.state import CritiqueReport
from nestor.ports.llm import LlmAuthenticationError, LlmResponse


def _sample_lecture() -> LectureDTC:
    return LectureDTC(
        course_metadata=CourseMetadata(
            course_id="CS-101",
            course_title="Algorithms",
            lecture_title="Intro",
            language="ru",
        ),
        blocks=[
            DTCBlock(
                index=0,
                time_range=TimeRange(start=0.0, end=10.0),
                board_content=r"O(n \log n)",
                lector_speech="Merge sort runs in n log n.",
                metadata=DTCBlockMetadata(confidence=0.95, has_formula=True),
            )
        ],
    )


class TestProductionRuntimeWiring:
    """Verify PipelineMode.PRODUCTION wires OpenRouterClient and TectonicCompiler."""

    def test_production_orchestrator_builds_without_api_key_and_uses_tectonic(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        settings = WebServerSettings(
            _env_file=None,  # type: ignore[call-arg]
            environment=Environment.TEST,
            pipeline_mode=PipelineMode.PRODUCTION,
        )
        orchestrator = build_orchestrator_for_settings(settings, EventBroadcaster())

        assert isinstance(orchestrator.tex_compiler, TectonicCompiler)
        assert resolve_compiler_mode(orchestrator) == "tectonic"

    @pytest.mark.asyncio
    async def test_lazy_openrouter_raises_auth_error_when_key_missing_on_call(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        proxy = _LazyOpenRouterLlmClient()

        with pytest.raises(LlmAuthenticationError, match="OPENROUTER_API_KEY"):
            await proxy.generate("test prompt")

    @pytest.mark.asyncio
    async def test_lazy_openrouter_picks_up_key_set_after_init_and_rebuilds_on_change(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        proxy = _LazyOpenRouterLlmClient()

        created_clients: list[MagicMock] = []

        def fake_openrouter_factory(*, config: object = None) -> MagicMock:
            instance = MagicMock()
            instance.generate = AsyncMock(
                return_value=LlmResponse[str](content=r"\section*{Test}", model="m1")
            )
            instance.generate_structured = AsyncMock(
                return_value=LlmResponse[CritiqueReport](
                    content="{}",
                    parsed=CritiqueReport(accepted=True, summary="ok", issues=[]),
                    model="m1",
                )
            )
            created_clients.append(instance)
            return instance

        monkeypatch.setattr(
            "nestor.adapters.inbound.web.runtime.OpenRouterClient",
            fake_openrouter_factory,
        )

        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-first")
        resp1 = await proxy.generate("prompt 1", model="openrouter/draft")
        assert resp1.content == r"\section*{Test}"
        assert len(created_clients) == 1

        # Same key reuses cached client
        await proxy.generate_structured("prompt 2", CritiqueReport, model="openrouter/critic")
        assert len(created_clients) == 1

        # Changed key rebuilds client
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-second")
        await proxy.generate("prompt 3")
        assert len(created_clients) == 2

    @pytest.mark.asyncio
    async def test_production_conspect_graph_calls_openrouter_for_drafting_and_critic(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-key")
        mock_client = MagicMock()
        mock_client.generate = AsyncMock(
            return_value=LlmResponse[str](
                content="\\documentclass{article}\n\\begin{document}\nHello\n\\end{document}",
                model="openrouter/draft",
            )
        )
        mock_client.generate_structured = AsyncMock(
            return_value=LlmResponse[CritiqueReport](
                content='{"accepted": true, "summary": "ok", "issues": []}',
                parsed=CritiqueReport(accepted=True, summary="ok", issues=[]),
                model="openrouter/critic",
            )
        )
        monkeypatch.setattr(
            "nestor.adapters.inbound.web.runtime.OpenRouterClient",
            lambda **_: mock_client,
        )

        settings = WebServerSettings(
            _env_file=None,  # type: ignore[call-arg]
            environment=Environment.TEST,
            pipeline_mode=PipelineMode.PRODUCTION,
        )
        orchestrator = build_orchestrator_for_settings(settings, EventBroadcaster())

        # Verify drafting and critic nodes invoke OpenRouterClient rather than stub nodes
        graph = orchestrator._conspect_graph
        drafting_node = graph.nodes["drafting"]
        critic_node = graph.nodes["critic"]

        lecture = _sample_lecture()
        draft_out = await drafting_node.ainvoke(
            {"lecture": lecture, "draft_attempts": 0, "critique_history": []},
            config={"configurable": {"drafting_model": "openrouter/draft"}},
        )
        assert mock_client.generate.await_count == 1
        assert mock_client.generate.await_args.kwargs["model"] == "openrouter/draft"

        await critic_node.ainvoke(
            {
                "lecture": lecture,
                "draft_tex": draft_out["draft_tex"],
                "draft_attempts": 1,
                "critique_history": [],
            },
            config={"configurable": {"critic_model": "openrouter/critic"}},
        )
        assert mock_client.generate_structured.await_count == 1
        assert mock_client.generate_structured.await_args.kwargs["model"] == "openrouter/critic"
