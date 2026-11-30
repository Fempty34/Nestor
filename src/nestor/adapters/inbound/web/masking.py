"""Secret and database DSN masking helpers for admin endpoints."""

from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

_SENSITIVE_QUERY_KEYS: frozenset[str] = frozenset(
    {"password", "pass", "pwd", "secret", "token", "api_key", "apikey"}
)


def mask_secret(value: str | None) -> str | None:
    """Mask an API key or shared token while preserving minimal non-sensitive context."""
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    if len(cleaned) <= 8:
        return "********"
    return f"{cleaned[:4]}***{cleaned[-4:]}"


def mask_database_url(url: str | None) -> str | None:
    """Mask credentials inside a database DSN while keeping scheme, host, and db name."""
    if url is None:
        return None
    cleaned = url.strip()
    if not cleaned:
        return None

    try:
        parsed = urlsplit(cleaned)
    except ValueError:
        return mask_secret(cleaned)

    if not parsed.scheme or not parsed.netloc:
        return mask_secret(cleaned)

    netloc = parsed.netloc
    if parsed.password is not None:
        userinfo = f"{parsed.username}:***" if parsed.username is not None else "***"
        host = parsed.hostname or ""
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        hostport = f"{host}:{parsed.port}" if parsed.port is not None else host
        netloc = f"{userinfo}@{hostport}"

    query = parsed.query
    if query:
        masked_params = [
            (key, "***" if key.lower() in _SENSITIVE_QUERY_KEYS else val)
            for key, val in parse_qsl(query, keep_blank_values=True)
        ]
        query = urlencode(masked_params)

    return urlunsplit((parsed.scheme, netloc, parsed.path, query, parsed.fragment))
