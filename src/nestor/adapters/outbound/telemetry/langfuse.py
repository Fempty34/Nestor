"""Langfuse observability integration for LLM adapters and LangGraph execution."""

import logging
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from langfuse import Langfuse, propagate_attributes
from langfuse.langchain import CallbackHandler

from nestor.core.config.telemetry import LangfuseConfig
from nestor.domain.contracts.dtc import CourseMetadata, LectureDTC

logger = logging.getLogger(__name__)

_active_client: Langfuse | None = None
_active_config: LangfuseConfig | None = None


@dataclass(frozen=True)
class TraceAttributes:
    """Normalized Langfuse trace attributes derived from session and lecture metadata."""

    session_id: str
    tags: list[str]
    metadata: dict[str, Any]
    trace_name: str | None = None


def set_active_langfuse_client(
    client: Langfuse | None,
    *,
    config: LangfuseConfig | None = None,
) -> None:
    """Set or clear the process-wide active Langfuse client (useful for lifecycle & tests)."""
    global _active_client, _active_config
    _active_client = client
    _active_config = config


def get_active_langfuse_client() -> Langfuse | None:
    """Return the active Langfuse client, lazily initializing from env if configured."""
    global _active_client, _active_config
    if _active_client is not None:
        return _active_client

    env_config = LangfuseConfig.from_env()
    if not env_config.is_configured:
        return None

    return initialize_langfuse(env_config)


def initialize_langfuse(config: LangfuseConfig | None = None) -> Langfuse | None:
    """Initialize and register the Langfuse client when credentials are configured."""
    global _active_client, _active_config
    resolved_config = config or LangfuseConfig.from_env()
    if not resolved_config.is_configured:
        logger.debug("Langfuse tracing disabled or credentials not configured; skipping init.")
        return None

    client = Langfuse(
        public_key=resolved_config.raw_public_key,
        secret_key=resolved_config.raw_secret_key,
        host=resolved_config.host,
        environment=resolved_config.environment,
        release=resolved_config.release,
        sample_rate=resolved_config.sample_rate,
        debug=resolved_config.debug,
    )
    _active_client = client
    _active_config = resolved_config
    logger.info("Langfuse tracing initialized (host=%s).", resolved_config.host)
    return client


def shutdown_langfuse() -> None:
    """Flush pending spans and shut down the active Langfuse client cleanly."""
    global _active_client, _active_config
    client = _active_client
    _active_client = None
    _active_config = None
    if client is None:
        return

    try:
        client.flush()
        client.shutdown()
    except Exception:
        logger.warning("Failed to flush/shutdown Langfuse client cleanly.", exc_info=True)


def build_lecture_trace_attributes(
    *,
    session_id: str,
    thread_id: str | None = None,
    course_metadata: CourseMetadata | None = None,
    lecture: LectureDTC | None = None,
    trace_name: str | None = None,
    extra_tags: Sequence[str] = (),
    extra_metadata: Mapping[str, Any] | None = None,
) -> TraceAttributes:
    """Build Langfuse session ID, lecture metadata tags, and structured metadata."""
    resolved_course = course_metadata or (lecture.course_metadata if lecture is not None else None)

    tags: list[str] = ["nestor"]
    metadata: dict[str, Any] = {"session_id": session_id}
    if thread_id:
        metadata["thread_id"] = thread_id

    if resolved_course is not None:
        metadata["course_id"] = resolved_course.course_id
        metadata["course_title"] = resolved_course.course_title
        metadata["language"] = resolved_course.language
        if resolved_course.lecture_title:
            metadata["lecture_title"] = resolved_course.lecture_title
        if resolved_course.lecture_number is not None:
            metadata["lecture_number"] = resolved_course.lecture_number

        for candidate_tag in (
            f"course:{resolved_course.course_id}",
            f"lang:{resolved_course.language}",
        ):
            if candidate_tag not in tags:
                tags.append(candidate_tag)

    if lecture is not None:
        metadata["block_count"] = len(lecture.blocks)

    for tag in extra_tags:
        cleaned = tag.strip()
        if cleaned and cleaned not in tags:
            tags.append(cleaned)

    if extra_metadata:
        metadata.update(extra_metadata)

    return TraceAttributes(
        session_id=session_id,
        tags=tags,
        metadata=metadata,
        trace_name=trace_name,
    )


def build_langgraph_callbacks(config: LangfuseConfig | None = None) -> list[Any]:
    """Return LangChain/LangGraph ``CallbackHandler`` list when Langfuse is active."""
    client = get_active_langfuse_client()
    if client is None:
        return []

    resolved_config = config or _active_config
    public_key = resolved_config.raw_public_key if resolved_config is not None else None
    return [CallbackHandler(public_key=public_key)]


def build_langgraph_trace_metadata(attributes: TraceAttributes) -> dict[str, Any]:
    """Build LangGraph ``config['metadata']`` payload recognized by Langfuse CallbackHandler."""
    payload: dict[str, Any] = {
        "langfuse_session_id": attributes.session_id,
        "langfuse_tags": list(attributes.tags),
    }
    payload.update(attributes.metadata)
    return payload


@contextmanager
def langfuse_trace_scope(
    *,
    session_id: str,
    thread_id: str | None = None,
    course_metadata: CourseMetadata | None = None,
    lecture: LectureDTC | None = None,
    trace_name: str = "nestor.pipeline",
    extra_tags: Sequence[str] = (),
    extra_metadata: Mapping[str, Any] | None = None,
    langfuse_client: Any = None,
) -> Iterator[TraceAttributes | None]:
    """Propagate Langfuse session ID and lecture metadata tags across child spans."""
    client = langfuse_client if langfuse_client is not None else get_active_langfuse_client()
    if client is None:
        yield None
        return

    attrs = build_lecture_trace_attributes(
        session_id=session_id,
        thread_id=thread_id,
        course_metadata=course_metadata,
        lecture=lecture,
        trace_name=trace_name,
        extra_tags=extra_tags,
        extra_metadata=extra_metadata,
    )
    with (
        client.start_as_current_observation(
            as_type="span",
            name=trace_name,
            metadata=attrs.metadata,
        ),
        propagate_attributes(
            session_id=attrs.session_id,
            tags=attrs.tags,
            metadata=attrs.metadata,
            trace_name=trace_name,
        ),
    ):
        yield attrs


@contextmanager
def observe_llm_generation(
    *,
    name: str,
    model: str,
    input_data: Any = None,
    model_parameters: dict[str, str | int | float | bool | list[str] | None] | None = None,
    metadata: dict[str, Any] | None = None,
    langfuse_client: Any = None,
) -> Iterator[Any]:
    """Wrap an LLM provider call in a Langfuse generation span when tracing is active."""
    client = langfuse_client if langfuse_client is not None else get_active_langfuse_client()
    if client is None:
        yield None
        return

    with client.start_as_current_observation(
        as_type="generation",
        name=name,
        model=model,
        input=input_data,
        model_parameters=model_parameters,
        metadata=metadata,
    ) as generation:
        try:
            yield generation
        except Exception as err:
            generation.update(
                level="ERROR",
                status_message=f"{type(err).__name__}: {err}",
            )
            raise


def extract_gemini_usage(response: Any) -> dict[str, int] | None:
    """Extract normalized token usage counts from a Google GenAI response."""
    usage_meta = getattr(response, "usage_metadata", None)
    if usage_meta is None:
        return None

    usage: dict[str, int] = {}
    prompt_tokens = getattr(usage_meta, "prompt_token_count", None)
    output_tokens = getattr(usage_meta, "candidates_token_count", None)
    total_tokens = getattr(usage_meta, "total_token_count", None)
    cached_tokens = getattr(usage_meta, "cached_content_token_count", None)

    if isinstance(prompt_tokens, int):
        usage["input"] = prompt_tokens
    if isinstance(output_tokens, int):
        usage["output"] = output_tokens
    if isinstance(total_tokens, int):
        usage["total"] = total_tokens
    elif "input" in usage and "output" in usage:
        usage["total"] = usage["input"] + usage["output"]
    if isinstance(cached_tokens, int) and cached_tokens > 0:
        usage["cache_read_input_tokens"] = cached_tokens

    return usage or None


def extract_openai_usage(response: Any) -> dict[str, int] | None:
    """Extract normalized token usage counts from an OpenAI/OpenRouter response."""
    usage_meta = getattr(response, "usage", None)
    if usage_meta is None:
        return None

    usage: dict[str, int] = {}
    prompt_tokens = getattr(usage_meta, "prompt_tokens", None)
    completion_tokens = getattr(usage_meta, "completion_tokens", None)
    total_tokens = getattr(usage_meta, "total_tokens", None)

    if isinstance(prompt_tokens, int):
        usage["input"] = prompt_tokens
    if isinstance(completion_tokens, int):
        usage["output"] = completion_tokens
    if isinstance(total_tokens, int):
        usage["total"] = total_tokens
    elif "input" in usage and "output" in usage:
        usage["total"] = usage["input"] + usage["output"]

    return usage or None
