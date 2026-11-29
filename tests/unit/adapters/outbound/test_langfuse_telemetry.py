"""Unit tests for Langfuse telemetry adapter, LLM generation spans, and LangGraph config."""

from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from nestor.adapters.outbound.llm.gemini import GeminiClient
from nestor.adapters.outbound.llm.openrouter import OpenRouterClient
from nestor.adapters.outbound.telemetry.langfuse import (
    build_langgraph_callbacks,
    build_langgraph_trace_metadata,
    build_lecture_trace_attributes,
    extract_gemini_usage,
    extract_openai_usage,
    langfuse_trace_scope,
    observe_llm_generation,
    set_active_langfuse_client,
)
from nestor.core.config.llm import GeminiConfig, OpenRouterConfig
from nestor.core.config.telemetry import LangfuseConfig
from nestor.domain.contracts.dtc import (
    CourseMetadata,
    DTCBlock,
    DTCBlockMetadata,
    LectureDTC,
    TimeRange,
)
from nestor.pipeline.orchestrator import PipelineOrchestrator


class _FakeObservation:
    def __init__(self, kwargs: dict[str, Any]) -> None:
        self.init_kwargs = kwargs
        self.updates: list[dict[str, Any]] = []

    def update(self, **kwargs: Any) -> None:
        self.updates.append(kwargs)


class _FakeLangfuseClient:
    def __init__(self) -> None:
        self.observations: list[_FakeObservation] = []

    @contextmanager
    def start_as_current_observation(self, **kwargs: Any) -> Iterator[_FakeObservation]:
        obs = _FakeObservation(kwargs)
        self.observations.append(obs)
        yield obs


@pytest.fixture(autouse=True)
def _reset_langfuse_singleton(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    set_active_langfuse_client(None)
    yield
    set_active_langfuse_client(None)


def _sample_lecture() -> LectureDTC:
    return LectureDTC(
        course_metadata=CourseMetadata(
            course_id="MATH-201",
            course_title="Linear Algebra",
            lecture_title="Spectral Theorem",
            lecture_number=7,
            language="en",
        ),
        blocks=[
            DTCBlock(
                index=0,
                time_range=TimeRange(start=0.0, end=30.0),
                board_content=r"A = Q \Lambda Q^T",
                lector_speech="Symmetric matrices are orthogonally diagonalizable.",
                metadata=DTCBlockMetadata(confidence=0.95, has_formula=True),
            )
        ],
    )


def test_build_lecture_trace_attributes_and_metadata() -> None:
    """Trace attributes include session_id, course/language tags, and lecture metadata."""
    lecture = _sample_lecture()
    attrs = build_lecture_trace_attributes(
        session_id="sess-42",
        thread_id="thread-42",
        lecture=lecture,
        extra_tags=("pipeline:conspect", "course:MATH-201"),
    )

    assert attrs.session_id == "sess-42"
    assert attrs.tags == ["nestor", "course:MATH-201", "lang:en", "pipeline:conspect"]
    assert attrs.metadata["session_id"] == "sess-42"
    assert attrs.metadata["thread_id"] == "thread-42"
    assert attrs.metadata["course_id"] == "MATH-201"
    assert attrs.metadata["course_title"] == "Linear Algebra"
    assert attrs.metadata["lecture_title"] == "Spectral Theorem"
    assert attrs.metadata["lecture_number"] == 7
    assert attrs.metadata["language"] == "en"
    assert attrs.metadata["block_count"] == 1

    lg_meta = build_langgraph_trace_metadata(attrs)
    assert lg_meta["langfuse_session_id"] == "sess-42"
    assert lg_meta["langfuse_tags"] == attrs.tags


def test_usage_extractors() -> None:
    """Gemini and OpenAI usage extractors normalize token counts cleanly."""
    gemini_resp = SimpleNamespace(
        usage_metadata=SimpleNamespace(
            prompt_token_count=120,
            candidates_token_count=45,
            total_token_count=165,
            cached_content_token_count=10,
        )
    )
    assert extract_gemini_usage(gemini_resp) == {
        "input": 120,
        "output": 45,
        "total": 165,
        "cache_read_input_tokens": 10,
    }

    openai_resp = SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens=200, completion_tokens=80, total_tokens=280)
    )
    assert extract_openai_usage(openai_resp) == {
        "input": 200,
        "output": 80,
        "total": 280,
    }
    assert extract_gemini_usage(SimpleNamespace()) is None
    assert extract_openai_usage(SimpleNamespace()) is None


def test_observe_llm_generation_noop_when_unconfigured() -> None:
    """When Langfuse is not configured, observe_llm_generation yields None cleanly."""
    with observe_llm_generation(name="test", model="gpt-4o") as gen:
        assert gen is None


def test_observe_llm_generation_records_error_on_exception() -> None:
    """Exceptions inside observe_llm_generation mark the observation with ERROR level."""
    fake_client = _FakeLangfuseClient()
    with (
        pytest.raises(RuntimeError, match="boom"),
        observe_llm_generation(name="test.gen", model="m1", langfuse_client=fake_client),
    ):
        raise RuntimeError("boom")

    assert len(fake_client.observations) == 1
    assert fake_client.observations[0].updates == [
        {"level": "ERROR", "status_message": "RuntimeError: boom"}
    ]


def test_langfuse_trace_scope_creates_root_span() -> None:
    """langfuse_trace_scope opens a root span and yields populated TraceAttributes."""
    fake_client = _FakeLangfuseClient()
    lecture = _sample_lecture()
    with langfuse_trace_scope(
        session_id="sess-99",
        thread_id="thread-99",
        lecture=lecture,
        trace_name="nestor.conspect",
        langfuse_client=fake_client,
    ) as attrs:
        assert attrs is not None
        assert attrs.session_id == "sess-99"

    assert len(fake_client.observations) == 1
    obs = fake_client.observations[0]
    assert obs.init_kwargs["as_type"] == "span"
    assert obs.init_kwargs["name"] == "nestor.conspect"
    assert obs.init_kwargs["metadata"]["course_id"] == "MATH-201"


@pytest.mark.asyncio
async def test_gemini_client_records_langfuse_generation_usage() -> None:
    """GeminiClient.generate emits a Langfuse generation with model and token usage."""
    fake_langfuse = _FakeLangfuseClient()
    set_active_langfuse_client(fake_langfuse)  # type: ignore[arg-type]

    fake_response = SimpleNamespace(
        text="Generated LaTeX",
        candidates=[SimpleNamespace(finish_reason=SimpleNamespace(name="STOP"))],
        usage_metadata=SimpleNamespace(
            prompt_token_count=50,
            candidates_token_count=25,
            total_token_count=75,
            cached_content_token_count=0,
        ),
    )
    mock_sdk_client = MagicMock()

    async def _fake_generate_content(**kwargs: Any) -> Any:
        return fake_response

    mock_sdk_client.aio.models.generate_content = _fake_generate_content
    client = GeminiClient(
        config=GeminiConfig(default_model="gemini-2.0-flash"),
        client=mock_sdk_client,
    )

    result = await client.generate("Write theorem", system_instruction="Be concise")
    assert result.content == "Generated LaTeX"
    assert len(fake_langfuse.observations) == 1
    obs = fake_langfuse.observations[0]
    assert obs.init_kwargs["as_type"] == "generation"
    assert obs.init_kwargs["name"] == "gemini.generate"
    assert obs.init_kwargs["model"] == "gemini-2.0-flash"
    assert obs.updates[0]["usage_details"] == {"input": 50, "output": 25, "total": 75}


@pytest.mark.asyncio
async def test_openrouter_client_records_langfuse_generation_usage() -> None:
    """OpenRouterClient.generate emits a Langfuse generation with model and token usage."""
    fake_langfuse = _FakeLangfuseClient()
    set_active_langfuse_client(fake_langfuse)  # type: ignore[arg-type]

    fake_response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="Patched LaTeX"),
                finish_reason="stop",
            )
        ],
        usage=SimpleNamespace(prompt_tokens=80, completion_tokens=40, total_tokens=120),
    )
    mock_sdk_client = MagicMock()

    async def _fake_create(**kwargs: Any) -> Any:
        return fake_response

    mock_sdk_client.chat.completions.create = _fake_create
    client = OpenRouterClient(
        config=OpenRouterConfig(default_model="anthropic/claude-opus-5.5"),
        client=mock_sdk_client,
    )

    result = await client.generate("Fix error")
    assert result.content == "Patched LaTeX"
    assert len(fake_langfuse.observations) == 1
    obs = fake_langfuse.observations[0]
    assert obs.init_kwargs["as_type"] == "generation"
    assert obs.init_kwargs["name"] == "openrouter.generate"
    assert obs.updates[0]["usage_details"] == {"input": 80, "output": 40, "total": 120}


def test_orchestrator_build_graph_config_attaches_callbacks_and_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When Langfuse is active, _build_graph_config attaches CallbackHandler and trace metadata."""
    fake_langfuse = _FakeLangfuseClient()
    set_active_langfuse_client(
        fake_langfuse,  # type: ignore[arg-type]
        config=LangfuseConfig(),
    )
    monkeypatch.setattr(
        "nestor.adapters.outbound.telemetry.langfuse.CallbackHandler",
        lambda public_key=None: SimpleNamespace(public_key=public_key, name="fake-cb"),
    )

    callbacks = build_langgraph_callbacks()
    assert len(callbacks) == 1

    lecture = _sample_lecture()
    config = PipelineOrchestrator._build_graph_config(
        "thread-1",
        session_id="sess-1",
        lecture=lecture,
    )
    assert config["configurable"] == {"thread_id": "thread-1"}
    assert len(config["callbacks"]) == 1
    assert config["metadata"]["langfuse_session_id"] == "sess-1"
    assert "course:MATH-201" in config["metadata"]["langfuse_tags"]
    assert config["metadata"]["lecture_title"] == "Spectral Theorem"
