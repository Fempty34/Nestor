"""Optional Web inbound adapter: FastAPI HTTP transport for the Nestor pipeline."""

from nestor.adapters.inbound.web.app import create_app
from nestor.adapters.inbound.web.broadcaster import EventBroadcaster
from nestor.adapters.inbound.web.logging import configure_logging, request_id_ctx
from nestor.adapters.inbound.web.middleware import RequestIdMiddleware
from nestor.adapters.inbound.web.schemas import (
    AgentStateEvent,
    CompilerLogEvent,
    DraftLatexSnapshotEvent,
    HealthResponse,
    HealthStatus,
    SessionDetailResponse,
    SessionOverrideRequest,
    SessionStatusEvent,
    StreamEvent,
    WebSocketErrorEvent,
    WebSocketEventType,
    WebSocketPongEvent,
)
from nestor.adapters.inbound.web.settings import (
    Environment,
    LogFormat,
    LogLevel,
    WebServerSettings,
    get_settings,
)

__all__ = [
    "AgentStateEvent",
    "CompilerLogEvent",
    "DraftLatexSnapshotEvent",
    "Environment",
    "EventBroadcaster",
    "HealthResponse",
    "HealthStatus",
    "LogFormat",
    "LogLevel",
    "RequestIdMiddleware",
    "SessionDetailResponse",
    "SessionOverrideRequest",
    "SessionStatusEvent",
    "StreamEvent",
    "WebServerSettings",
    "WebSocketErrorEvent",
    "WebSocketEventType",
    "WebSocketPongEvent",
    "configure_logging",
    "create_app",
    "get_settings",
    "request_id_ctx",
]
