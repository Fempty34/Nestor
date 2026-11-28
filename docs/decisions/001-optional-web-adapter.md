# ADR-001: FastAPI Server as an Optional Inbound Adapter

- **Status:** Accepted
- **Date:** 2026-11-28

## Context

Nestor's primary value lies in its lecture preprocessing contour (`LecturePreprocessor`) and stateful LaTeX verification/compilation graph (`build_conspect_graph`). However, Nestor also supports an optional Web Portal (upload, progress tracking, Human-in-the-Loop review) exposed over HTTP.

Tightly coupling FastAPI, Uvicorn, or HTTP settings into `nestor.core` or `[project].dependencies` would force CLI/library consumers and batch workers to install web server dependencies and mix HTTP transport concerns with domain contracts and LangGraph orchestration.

## Decision

1. **Hexagonal Placement (`src/nestor/adapters/inbound/web/`):**
   The FastAPI application, `WebServerSettings`, logging configuration, middlewares (`RequestIdMiddleware`, `CORSMiddleware`), and HTTP routes reside exclusively under `src/nestor/adapters/inbound/web/`.
   - `nestor`, `nestor.core`, `nestor.domain`, `nestor.ports`, `nestor.pipeline`, and `nestor.adapters.outbound` must never import from `nestor.adapters.inbound.web`, `fastapi`, `starlette`, or `uvicorn`.
2. **Optional Packaging Extra (`nestor[web]`):**
   `fastapi`, `pydantic-settings`, and `uvicorn[standard]` are declared under `[project.optional-dependencies].web` in `pyproject.toml` rather than `[project].dependencies`. Core library/CLI users only install the pipeline runtime; HTTP server deployments opt in via `uv sync --extra web` or `pip install nestor[web]`.
3. **Adapter-Local Settings (`NESTOR_WEB_*`):**
   `WebServerSettings` uses `pydantic-settings` (`BaseSettings`) with `env_prefix="NESTOR_WEB_"` inside the web adapter instead of expanding `nestor.core.config`, keeping core configuration free of HTTP concerns and `pydantic-settings`.
4. **Application Factory (`create_app`):**
   `app.py` exposes `create_app(settings=None)` with zero import-time side effects; module-level instantiation is isolated to `asgi.py` and `__main__.py`.

## Options Considered

1. **Put `app.py` and `ServerSettings` in `nestor.core` / top-level `nestor.api`:**
   - *Pros:* Slightly shorter import paths (`nestor.api`).
   - *Cons:* Leaks HTTP framework concepts into core; pulls FastAPI/Starlette/Uvicorn into every installation.
2. **Optional Inbound Adapter (`nestor.adapters.inbound.web` + `[project.optional-dependencies].web`):**
   - *Pros:* Clean Ports & Adapters boundary; core stays usable headless (CLI, Python library, batch worker); easy to swap or remove HTTP transport; architecture invariant can be enforced in unit tests.
   - *Cons:* Slightly deeper package path (`nestor.adapters.inbound.web.asgi:app`) and requires `nestor[web]` extra when deploying the HTTP server.

## Consequences

- Core tests and headless pipeline executions run without touching FastAPI or ASGI lifecycles.
- An architecture isolation unit test asserts that importing core Nestor modules does not load `fastapi`, `starlette`, or `uvicorn`.
- Future endpoints (`/lectures`, `/jobs`, WebSocket streams) should live as routers in `src/nestor/adapters/inbound/web/routes/` and invoke pipeline facades via dependency injection rather than embedding business logic in route handlers.
