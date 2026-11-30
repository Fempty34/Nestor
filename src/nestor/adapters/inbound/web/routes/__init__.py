"""HTTP and WebSocket route definitions for the web adapter."""

from nestor.adapters.inbound.web.routes.admin_config import router as admin_config_router
from nestor.adapters.inbound.web.routes.admin_env import router as admin_env_router
from nestor.adapters.inbound.web.routes.admin_logs import router as admin_logs_router
from nestor.adapters.inbound.web.routes.admin_stats import router as admin_stats_router
from nestor.adapters.inbound.web.routes.config import router as config_router
from nestor.adapters.inbound.web.routes.courses import router as courses_router
from nestor.adapters.inbound.web.routes.health import router as health_router
from nestor.adapters.inbound.web.routes.sessions import router as sessions_router
from nestor.adapters.inbound.web.routes.ws import router as ws_router

__all__ = [
    "admin_config_router",
    "admin_env_router",
    "admin_logs_router",
    "admin_stats_router",
    "config_router",
    "courses_router",
    "health_router",
    "sessions_router",
    "ws_router",
]
