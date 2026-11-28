"""Module entrypoint to run the optional Nestor web adapter via ``python -m``."""

import uvicorn

from nestor.adapters.inbound.web.app import create_app
from nestor.adapters.inbound.web.settings import get_settings


def main() -> None:
    """Launch Uvicorn serving the FastAPI web adapter."""
    settings = get_settings()
    uvicorn.run(
        create_app(settings),
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level.value.lower(),
    )


if __name__ == "__main__":
    main()
