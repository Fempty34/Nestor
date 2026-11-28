"""Default ASGI application entrypoint for Uvicorn / Gunicorn workers.

Run with: ``uv run --extra web uvicorn nestor.adapters.inbound.web.asgi:app``.
"""

from nestor.adapters.inbound.web.app import create_app

app = create_app()
