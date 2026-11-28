"""HTTP route definitions for the web adapter."""

from nestor.adapters.inbound.web.routes.health import router as health_router

__all__ = ["health_router"]
