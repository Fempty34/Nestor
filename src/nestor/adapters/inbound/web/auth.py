"""Admin authentication dependency for /api/v1/admin/* HTTP and WebSocket routes."""

import hmac

from fastapi import HTTPException, status
from starlette.requests import HTTPConnection

from nestor.adapters.inbound.web.settings import Environment, WebServerSettings

ADMIN_TOKEN_HEADER = "X-Admin-Token"


def _extract_admin_token(connection: HTTPConnection) -> str | None:
    """Extract admin token from X-Admin-Token or Authorization: Bearer headers."""
    header_token = connection.headers.get(ADMIN_TOKEN_HEADER)
    if header_token is not None:
        cleaned = header_token.strip()
        if cleaned:
            return cleaned

    auth_header = connection.headers.get("Authorization")
    if auth_header is not None:
        scheme, _, credentials = auth_header.strip().partition(" ")
        if scheme.lower() == "bearer":
            cleaned = credentials.strip()
            if cleaned:
                return cleaned

    return None


def require_admin_access(connection: HTTPConnection) -> str:
    """Enforce configurable admin token authentication on /api/v1/admin/* endpoints.

    Behavior:
    - When ``WebServerSettings.admin_token`` is configured, requires a matching
      ``X-Admin-Token`` header or ``Authorization: Bearer <token>`` header.
      Missing credentials return ``401 Unauthorized``; invalid credentials
      return ``403 Forbidden``.
    - When ``admin_token`` is ``None`` in ``production``, fails closed with
      ``403 Forbidden``.
    - When ``admin_token`` is ``None`` in non-production environments
      (``development``, ``staging``, ``test``), allows access for local tooling.
    """
    settings: WebServerSettings = connection.app.state.settings
    expected = settings.admin_token.get_secret_value() if settings.admin_token is not None else None

    if expected is None:
        if settings.environment == Environment.PRODUCTION:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Admin access is disabled because admin_token is not configured.",
            )
        return "admin-local"

    provided = _extract_admin_token(connection)
    if provided is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing admin authentication credentials.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8")):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid admin authentication credentials.",
        )

    return "admin"
