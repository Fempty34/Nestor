# syntax=docker/dockerfile:1.7

ARG PYTHON_VERSION=3.12
ARG UV_VERSION=0.13.7
ARG TECTONIC_VERSION=0.15.0

FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv

# -----------------------------------------------------------------------------
# Stage 1: Fetch Tectonic TeX engine binary for the target architecture
# -----------------------------------------------------------------------------
FROM debian:bookworm-slim AS tex-installer

ARG TARGETARCH
ARG TECTONIC_VERSION

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    tar \
    && rm -rf /var/lib/apt/lists/*

RUN set -eux; \
    case "${TARGETARCH}" in \
        amd64) TECTONIC_ASSET="tectonic-${TECTONIC_VERSION}-x86_64-unknown-linux-gnu.tar.gz" ;; \
        arm64) TECTONIC_ASSET="tectonic-${TECTONIC_VERSION}-aarch64-unknown-linux-musl.tar.gz" ;; \
        *) echo "Unsupported TARGETARCH: ${TARGETARCH}" >&2; exit 1 ;; \
    esac; \
    curl -fsSL "https://github.com/tectonic-typesetting/tectonic/releases/download/tectonic%40${TECTONIC_VERSION}/${TECTONIC_ASSET}" \
        -o /tmp/tectonic.tar.gz; \
    tar -xzf /tmp/tectonic.tar.gz -C /usr/local/bin tectonic; \
    chmod +x /usr/local/bin/tectonic; \
    rm -f /tmp/tectonic.tar.gz

# -----------------------------------------------------------------------------
# Stage 2: Resolve and install Python dependencies with uv
# -----------------------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim-bookworm AS builder

COPY --from=uv /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    UV_PROJECT_ENVIRONMENT=/app/.venv

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --extra web --no-install-project

COPY README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev --extra web --no-editable

# -----------------------------------------------------------------------------
# Stage 3: Minimal production runtime with Python, FFmpeg, and Tectonic
# -----------------------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim-bookworm AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    ffmpeg \
    fontconfig \
    fonts-cmu \
    libfontconfig1 \
    libfreetype6 \
    libgraphite2-3 \
    libharfbuzz-icu0 \
    libharfbuzz0b \
    libicu72 \
    libssl3 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=tex-installer /usr/local/bin/tectonic /usr/local/bin/tectonic

RUN tectonic --version \
    && ffmpeg -version | head -n 1 \
    && fc-cache -f

RUN groupadd --system --gid 10001 nestor \
    && useradd --system --uid 10001 --gid nestor --create-home --home-dir /home/nestor nestor

WORKDIR /app

COPY --from=builder --chown=nestor:nestor /app/.venv /app/.venv
COPY --chown=nestor:nestor alembic.ini ./
COPY --chown=nestor:nestor migrations ./migrations

RUN mkdir -p /data/uploads /data/tectonic-cache \
    && chown -R nestor:nestor /data /app

ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    XDG_CACHE_HOME=/data/tectonic-cache \
    NESTOR_WEB_HOST=0.0.0.0 \
    NESTOR_WEB_PORT=8000 \
    NESTOR_WEB_UPLOAD_DIR=/data/uploads

USER nestor

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"]

CMD ["python", "-m", "nestor.adapters.inbound.web"]
