"""Optional Web inbound adapter: FastAPI HTTP transport for the Nestor pipeline."""

from nestor.adapters.inbound.web.app import create_app
from nestor.adapters.inbound.web.broadcaster import EventBroadcaster
from nestor.adapters.inbound.web.logging import (
    LogEntry,
    RingBufferLogHandler,
    configure_logging,
    request_id_ctx,
)
from nestor.adapters.inbound.web.middleware import RequestIdMiddleware
from nestor.adapters.inbound.web.schemas import (
    AdminLogsResponse,
    AgentStateEvent,
    CompilerLogEvent,
    DraftLatexSnapshotEvent,
    HealthResponse,
    HealthStatus,
    LogStreamEvent,
    SessionDetailResponse,
    SessionOverrideRequest,
    SessionStatusEvent,
    StageProgressEvent,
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
    "AdminLogsResponse",
    "AgentStateEvent",
    "CompilerLogEvent",
    "DraftLatexSnapshotEvent",
    "Environment",
    "EventBroadcaster",
    "HealthResponse",
    "HealthStatus",
    "LogEntry",
    "LogFormat",
    "LogLevel",
    "LogStreamEvent",
    "RequestIdMiddleware",
    "RingBufferLogHandler",
    "SessionDetailResponse",
    "SessionOverrideRequest",
    "SessionStatusEvent",
    "StageProgressEvent",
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
