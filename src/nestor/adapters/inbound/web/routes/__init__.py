"""HTTP and WebSocket route definitions for the web adapter."""

from nestor.adapters.inbound.web.routes.health import router as health_router
from nestor.adapters.inbound.web.routes.ws import router as ws_router

__all__ = ["health_router", "ws_router"]
