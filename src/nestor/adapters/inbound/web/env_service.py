"""Service for safely reading, validating, masking, and atomically updating .env files."""

from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, SecretStr, ValidationError

from nestor.adapters.inbound.web.masking import mask_database_url, mask_secret
from nestor.adapters.inbound.web.settings import (
    Environment,
    LogFormat,
    LogLevel,
    PipelineMode,
    WebServerSettings,
)
from nestor.core.config.audio import FFmpegConfig
from nestor.core.config.compiler import TectonicConfig
from nestor.core.config.database import DatabaseConfig
from nestor.core.config.telemetry import LangfuseConfig

_ENV_LINE_RE = re.compile(
    r"^(?P<indent>\s*)(?P<export>export\s+)?(?P<key>[A-Za-z_][A-Za-z0-9_]*)=(?P<rest>.*)$"
)
_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})


class EnvGroup(StrEnum):
    """Logical configuration group for .env variables."""

    WEB = "Web"
    DATABASE = "Database"
    TOOLING = "Tooling"
    LLM = "LLM"
    LANGFUSE = "Langfuse"
    FRONTEND = "Frontend"


class EnvVarType(StrEnum):
    """Value type classification for .env variables."""

    STRING = "string"
    INT = "int"
    BOOL = "bool"
    ENUM = "enum"
    SECRET = "secret"
    JSON = "json"


class ReloadPolicy(StrEnum):
    """Whether changes to a variable can be hot-reloaded or require process restart."""

    HOT_RELOAD = "hot_reload"
    RESTART_REQUIRED = "restart_required"


@dataclass(frozen=True, slots=True)
class EnvVarMetadata:
    """Metadata descriptor for a known .env variable."""

    key: str
    group: EnvGroup
    type: EnvVarType
    reload_policy: ReloadPolicy
    description: str
    options: tuple[str, ...] | None = None
    is_dsn: bool = False


ENV_METADATA_LIST: tuple[EnvVarMetadata, ...] = (
    # --- Web ---
    EnvVarMetadata(
        key="NESTOR_WEB_ENVIRONMENT",
        group=EnvGroup.WEB,
        type=EnvVarType.ENUM,
        reload_policy=ReloadPolicy.RESTART_REQUIRED,
        description="Deployment environment identifier for the web adapter.",
        options=tuple(item.value for item in Environment),
    ),
    EnvVarMetadata(
        key="NESTOR_WEB_PORT",
        group=EnvGroup.WEB,
        type=EnvVarType.INT,
        reload_policy=ReloadPolicy.RESTART_REQUIRED,
        description="TCP port for the FastAPI web server (1-65535).",
    ),
    EnvVarMetadata(
        key="NESTOR_WEB_LOG_LEVEL",
        group=EnvGroup.WEB,
        type=EnvVarType.ENUM,
        reload_policy=ReloadPolicy.HOT_RELOAD,
        description="Python logging level for the Nestor backend.",
        options=tuple(item.value for item in LogLevel),
    ),
    EnvVarMetadata(
        key="NESTOR_WEB_LOG_FORMAT",
        group=EnvGroup.WEB,
        type=EnvVarType.ENUM,
        reload_policy=ReloadPolicy.RESTART_REQUIRED,
        description="Log output serialization format.",
        options=tuple(item.value for item in LogFormat),
    ),
    EnvVarMetadata(
        key="NESTOR_WEB_PIPELINE_MODE",
        group=EnvGroup.WEB,
        type=EnvVarType.ENUM,
        reload_policy=ReloadPolicy.RESTART_REQUIRED,
        description="Pipeline adapter wiring mode ('demo' or 'production').",
        options=tuple(item.value for item in PipelineMode),
    ),
    EnvVarMetadata(
        key="NESTOR_WEB_USE_REAL_TECTONIC",
        group=EnvGroup.WEB,
        type=EnvVarType.BOOL,
        reload_policy=ReloadPolicy.RESTART_REQUIRED,
        description="Use real Tectonic compiler even in demo mode when available.",
    ),
    EnvVarMetadata(
        key="NESTOR_WEB_CORS_ALLOW_ORIGINS",
        group=EnvGroup.WEB,
        type=EnvVarType.JSON,
        reload_policy=ReloadPolicy.RESTART_REQUIRED,
        description="JSON array of allowed CORS origins.",
    ),
    EnvVarMetadata(
        key="NESTOR_WEB_AUTO_RUN_MIGRATIONS",
        group=EnvGroup.WEB,
        type=EnvVarType.BOOL,
        reload_policy=ReloadPolicy.RESTART_REQUIRED,
        description="Automatically run Alembic migrations on startup when database_url is set.",
    ),
    # --- Database ---
    EnvVarMetadata(
        key="POSTGRES_USER",
        group=EnvGroup.DATABASE,
        type=EnvVarType.STRING,
        reload_policy=ReloadPolicy.RESTART_REQUIRED,
        description="PostgreSQL database username.",
    ),
    EnvVarMetadata(
        key="POSTGRES_PASSWORD",
        group=EnvGroup.DATABASE,
        type=EnvVarType.SECRET,
        reload_policy=ReloadPolicy.RESTART_REQUIRED,
        description="PostgreSQL database password.",
    ),
    EnvVarMetadata(
        key="POSTGRES_DB",
        group=EnvGroup.DATABASE,
        type=EnvVarType.STRING,
        reload_policy=ReloadPolicy.RESTART_REQUIRED,
        description="PostgreSQL database name.",
    ),
    EnvVarMetadata(
        key="POSTGRES_PORT",
        group=EnvGroup.DATABASE,
        type=EnvVarType.INT,
        reload_policy=ReloadPolicy.RESTART_REQUIRED,
        description="PostgreSQL TCP port (1-65535).",
    ),
    EnvVarMetadata(
        key="NESTOR_WEB_DATABASE_URL",
        group=EnvGroup.DATABASE,
        type=EnvVarType.SECRET,
        reload_policy=ReloadPolicy.RESTART_REQUIRED,
        description="PostgreSQL connection DSN for async persistence and checkpoints.",
        is_dsn=True,
    ),
    # --- Tooling ---
    EnvVarMetadata(
        key="TECTONIC_TIMEOUT",
        group=EnvGroup.TOOLING,
        type=EnvVarType.INT,
        reload_policy=ReloadPolicy.HOT_RELOAD,
        description="Maximum execution timeout in seconds per Tectonic compilation run.",
    ),
    EnvVarMetadata(
        key="FFMPEG_TIMEOUT",
        group=EnvGroup.TOOLING,
        type=EnvVarType.INT,
        reload_policy=ReloadPolicy.HOT_RELOAD,
        description="Maximum execution timeout in seconds per FFmpeg subprocess.",
    ),
    # --- LLM ---
    EnvVarMetadata(
        key="GEMINI_API_KEY",
        group=EnvGroup.LLM,
        type=EnvVarType.SECRET,
        reload_policy=ReloadPolicy.HOT_RELOAD,
        description="Google Gemini API key for multimodal preprocessing and LLM calls.",
    ),
    EnvVarMetadata(
        key="OPENROUTER_API_KEY",
        group=EnvGroup.LLM,
        type=EnvVarType.SECRET,
        reload_policy=ReloadPolicy.HOT_RELOAD,
        description="OpenRouter API key for drafting and critic LLM calls.",
    ),
    # --- Langfuse ---
    EnvVarMetadata(
        key="LANGFUSE_ENABLED",
        group=EnvGroup.LANGFUSE,
        type=EnvVarType.BOOL,
        reload_policy=ReloadPolicy.RESTART_REQUIRED,
        description="Enable Langfuse observability tracing when keys are configured.",
    ),
    EnvVarMetadata(
        key="LANGFUSE_PUBLIC_KEY",
        group=EnvGroup.LANGFUSE,
        type=EnvVarType.SECRET,
        reload_policy=ReloadPolicy.RESTART_REQUIRED,
        description="Langfuse project public API key.",
    ),
    EnvVarMetadata(
        key="LANGFUSE_SECRET_KEY",
        group=EnvGroup.LANGFUSE,
        type=EnvVarType.SECRET,
        reload_policy=ReloadPolicy.RESTART_REQUIRED,
        description="Langfuse project secret API key.",
    ),
    EnvVarMetadata(
        key="LANGFUSE_HOST",
        group=EnvGroup.LANGFUSE,
        type=EnvVarType.STRING,
        reload_policy=ReloadPolicy.RESTART_REQUIRED,
        description="Langfuse API host URL.",
    ),
    # --- Frontend ---
    EnvVarMetadata(
        key="FRONTEND_PORT",
        group=EnvGroup.FRONTEND,
        type=EnvVarType.INT,
        reload_policy=ReloadPolicy.RESTART_REQUIRED,
        description="Exposed TCP port for the Next.js frontend container (1-65535).",
    ),
    EnvVarMetadata(
        key="NEXT_PUBLIC_API_URL",
        group=EnvGroup.FRONTEND,
        type=EnvVarType.STRING,
        reload_policy=ReloadPolicy.RESTART_REQUIRED,
        description="Public HTTP base URL for the backend API.",
    ),
    EnvVarMetadata(
        key="NEXT_PUBLIC_WS_URL",
        group=EnvGroup.FRONTEND,
        type=EnvVarType.STRING,
        reload_policy=ReloadPolicy.RESTART_REQUIRED,
        description="Optional public WebSocket URL override for the frontend.",
    ),
    EnvVarMetadata(
        key="NEXT_PUBLIC_USE_MOCKS",
        group=EnvGroup.FRONTEND,
        type=EnvVarType.BOOL,
        reload_policy=ReloadPolicy.RESTART_REQUIRED,
        description="Enable frontend mock data mode.",
    ),
)

ENV_REGISTRY: dict[str, EnvVarMetadata] = {meta.key: meta for meta in ENV_METADATA_LIST}


class EnvFieldError(BaseModel):
    """Structured validation error for a specific .env key."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    key: str
    message: str


class EnvValidationError(ValueError):
    """Raised when dry-run validation of proposed .env updates fails."""

    def __init__(self, errors: list[EnvFieldError]) -> None:
        self.errors = errors
        summary = "; ".join(f"{err.key}: {err.message}" for err in errors)
        super().__init__(f"Environment validation failed: {summary}")


class EnvEntryRead(BaseModel):
    """Read-safe representation of a single .env variable."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    key: str
    group: EnvGroup
    type: EnvVarType
    reload_policy: ReloadPolicy
    description: str
    options: list[str] | None = None
    is_set: bool
    value: str | None = None
    masked_value: str | None = None


class EnvSnapshot(BaseModel):
    """Grouped and flat read-only snapshot of .env configuration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    env_file_exists: bool
    backup_exists: bool
    entries: list[EnvEntryRead]
    groups: dict[EnvGroup, list[EnvEntryRead]]


class EnvUpdateResult(BaseModel):
    """Result returned after a validated and atomic .env update."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    updated_keys: list[str]
    restart_required: bool
    backup_created: bool
    snapshot: EnvSnapshot


@dataclass(frozen=True, slots=True)
class _ParsedEnvLine:
    """Internal representation of a single line in a .env file."""

    raw: str
    key: str | None = None
    value: str | None = None
    indent: str = ""
    export_prefix: str = ""
    inline_comment: str = ""
    quote_char: str | None = None


def _parse_value_and_comment(rest: str) -> tuple[str, str, str | None]:
    """Parse a dotenv value expression and preserve any trailing inline comment."""
    stripped = rest.lstrip()
    if not stripped:
        return "", "", None

    if stripped[0] in ('"', "'"):
        quote = stripped[0]
        chars: list[str] = []
        escaped = False
        idx = 1
        while idx < len(stripped):
            ch = stripped[idx]
            if escaped:
                if quote == '"' and ch == "n":
                    chars.append("\n")
                elif quote == '"' and ch == "r":
                    chars.append("\r")
                elif quote == '"' and ch == "t":
                    chars.append("\t")
                else:
                    chars.append(ch)
                escaped = False
            elif ch == "\\" and quote == '"':
                escaped = True
            elif ch == quote:
                trailing = stripped[idx + 1 :]
                return "".join(chars), trailing, quote
            else:
                chars.append(ch)
            idx += 1
        # Unclosed quote: fall back to literal value without trailing comment.
        return stripped, "", None

    # Unquoted value: inline comment starts at whitespace followed by '#'
    for idx, ch in enumerate(rest):
        if ch == "#" and (idx == 0 or rest[idx - 1].isspace()):
            value_part = rest[:idx].rstrip()
            comment_part = rest[idx:]
            leading_ws_len = len(rest[:idx]) - len(value_part)
            inline_comment = (
                (" " * leading_ws_len) + comment_part if leading_ws_len else comment_part
            )
            return value_part.strip(), inline_comment, None

    return rest.strip(), "", None


def _format_env_value(value: str, preferred_quote: str | None = None) -> str:
    """Serialize a dotenv value safely, quoting only when needed or previously quoted."""
    if value == "":
        return ""

    needs_quotes = (
        any(ch.isspace() for ch in value)
        or "#" in value
        or "\n" in value
        or "\r" in value
        or preferred_quote is not None
    )
    if not needs_quotes:
        return value

    if preferred_quote == "'" and "'" not in value and "\n" not in value and "\r" not in value:
        return f"'{value}'"

    escaped = (
        value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\r", "\\r")
    )
    return f'"{escaped}"'


class EnvDocument:
    """Lossless .env parser and writer preserving comments, blank lines, and key ordering."""

    def __init__(
        self, lines: list[_ParsedEnvLine], line_ending: str = "\n", trailing_newline: bool = True
    ) -> None:
        self._lines = lines
        self._line_ending = line_ending
        self._trailing_newline = trailing_newline

    @classmethod
    def parse(cls, text: str) -> EnvDocument:
        """Parse raw .env text into a structured document."""
        if not text:
            return cls(lines=[], line_ending="\n", trailing_newline=True)

        crlf_count = text.count("\r\n")
        lf_count = text.count("\n") - crlf_count
        line_ending = "\r\n" if crlf_count > lf_count else "\n"
        trailing_newline = text.endswith("\n")

        raw_lines = text.splitlines()
        parsed_lines: list[_ParsedEnvLine] = []
        for raw in raw_lines:
            stripped = raw.strip()
            if not stripped or stripped.startswith("#"):
                parsed_lines.append(_ParsedEnvLine(raw=raw))
                continue

            match = _ENV_LINE_RE.match(raw)
            if match is None:
                parsed_lines.append(_ParsedEnvLine(raw=raw))
                continue

            value, inline_comment, quote_char = _parse_value_and_comment(match.group("rest"))
            parsed_lines.append(
                _ParsedEnvLine(
                    raw=raw,
                    key=match.group("key"),
                    value=value,
                    indent=match.group("indent"),
                    export_prefix=match.group("export") or "",
                    inline_comment=inline_comment,
                    quote_char=quote_char,
                )
            )

        return cls(lines=parsed_lines, line_ending=line_ending, trailing_newline=trailing_newline)

    def to_dict(self) -> dict[str, str]:
        """Return a mapping of all keys in the document to their parsed string values."""
        result: dict[str, str] = {}
        for line in self._lines:
            if line.key is not None and line.value is not None:
                result[line.key] = line.value
        return result

    def apply_updates(self, updates: dict[str, str]) -> EnvDocument:
        """Return a new EnvDocument with updated values applied in-place."""
        remaining = dict(updates)
        new_lines: list[_ParsedEnvLine] = []

        for line in self._lines:
            if line.key is not None and line.key in remaining:
                new_val = remaining.pop(line.key)
                formatted_val = _format_env_value(new_val, preferred_quote=line.quote_char)
                new_raw = f"{line.indent}{line.export_prefix}{line.key}={formatted_val}{line.inline_comment}"
                new_lines.append(
                    _ParsedEnvLine(
                        raw=new_raw,
                        key=line.key,
                        value=new_val,
                        indent=line.indent,
                        export_prefix=line.export_prefix,
                        inline_comment=line.inline_comment,
                        quote_char=line.quote_char,
                    )
                )
            else:
                new_lines.append(line)

        for key, new_val in remaining.items():
            formatted_val = _format_env_value(new_val)
            new_raw = f"{key}={formatted_val}"
            new_lines.append(_ParsedEnvLine(raw=new_raw, key=key, value=new_val))

        return EnvDocument(
            lines=new_lines,
            line_ending=self._line_ending,
            trailing_newline=self._trailing_newline,
        )

    def render(self) -> str:
        """Render the document back to .env file text."""
        if not self._lines:
            return ""
        body = self._line_ending.join(line.raw for line in self._lines)
        return f"{body}{self._line_ending}" if self._trailing_newline else body


def _mask_entry_value(meta: EnvVarMetadata, raw_value: str | None) -> tuple[bool, str | None]:
    """Compute (is_set, masked_value) for a secret metadata entry."""
    if raw_value is None or not raw_value.strip():
        return False, None
    if meta.is_dsn:
        return True, mask_database_url(raw_value)
    return True, mask_secret(raw_value)


def _parse_bool_strict(raw: str) -> bool:
    normalized = raw.strip().lower()
    if normalized in _TRUE_VALUES:
        return True
    if normalized in _FALSE_VALUES:
        return False
    msg = f"Invalid boolean value {raw!r}; expected one of true/false/1/0/yes/no/on/off."
    raise ValueError(msg)


def _validate_single_field(meta: EnvVarMetadata, raw_value: str) -> None:
    """Validate a single variable against its registry type and enum constraints."""
    cleaned = raw_value.strip()

    if meta.type == EnvVarType.INT:
        try:
            int(cleaned)
        except ValueError as exc:
            msg = f"Expected integer, got {raw_value!r}."
            raise ValueError(msg) from exc
    elif meta.type == EnvVarType.BOOL:
        _parse_bool_strict(raw_value)
    elif meta.type == EnvVarType.ENUM:
        if meta.options is None:
            return
        candidate = cleaned.upper() if meta.key == "NESTOR_WEB_LOG_LEVEL" else cleaned.lower()
        if candidate not in meta.options:
            allowed = ", ".join(meta.options)
            msg = f"Invalid value {raw_value!r}; expected one of: {allowed}."
            raise ValueError(msg)
    elif meta.type == EnvVarType.JSON:
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            msg = f"Invalid JSON value: {exc.msg}."
            raise ValueError(msg) from exc
        if meta.key == "NESTOR_WEB_CORS_ALLOW_ORIGINS" and (
            not isinstance(parsed, list) or not all(isinstance(item, str) for item in parsed)
        ):
            msg = "NESTOR_WEB_CORS_ALLOW_ORIGINS must be a JSON array of strings."
            raise ValueError(msg)


def _collect_pydantic_errors(
    exc: ValidationError, key_map: dict[str, str], default_key: str
) -> list[EnvFieldError]:
    """Translate Pydantic ValidationError into field-level EnvFieldError records."""
    errors: list[EnvFieldError] = []
    for err in exc.errors():
        loc = err.get("loc", ())
        msg = str(err.get("msg", "Invalid value."))
        if loc:
            env_key = key_map.get(str(loc[0]), default_key)
        else:
            matched_key = next(
                (mapped for field_name, mapped in key_map.items() if field_name in msg),
                default_key,
            )
            env_key = matched_key
        errors.append(EnvFieldError(key=env_key, message=msg))
    return errors


def validate_env_dry_run(merged_env: dict[str, str], updated_keys: set[str]) -> None:
    """Validate merged environment configuration against WebServerSettings and core/config/*."""
    errors: list[EnvFieldError] = []

    # 1. Per-key type and enum validation for all updated keys
    for key in sorted(updated_keys):
        meta = ENV_REGISTRY.get(key)
        if meta is None:
            errors.append(EnvFieldError(key=key, message="Unknown environment variable."))
            continue
        raw_val = merged_env.get(key, "")
        # Allow empty string for optional strings/secrets (e.g. clearing an API key or NEXT_PUBLIC_WS_URL)
        if raw_val == "" and meta.type in (EnvVarType.STRING, EnvVarType.SECRET):
            continue
        try:
            _validate_single_field(meta, raw_val)
        except ValueError as exc:
            errors.append(EnvFieldError(key=key, message=str(exc)))

    if errors:
        raise EnvValidationError(errors)

    # 2. Cross-field validation against WebServerSettings
    web_field_key_map = {
        "environment": "NESTOR_WEB_ENVIRONMENT",
        "port": "NESTOR_WEB_PORT",
        "log_level": "NESTOR_WEB_LOG_LEVEL",
        "log_format": "NESTOR_WEB_LOG_FORMAT",
        "pipeline_mode": "NESTOR_WEB_PIPELINE_MODE",
        "use_real_tectonic": "NESTOR_WEB_USE_REAL_TECTONIC",
        "cors_allow_origins": "NESTOR_WEB_CORS_ALLOW_ORIGINS",
        "auto_run_migrations": "NESTOR_WEB_AUTO_RUN_MIGRATIONS",
        "database_url": "NESTOR_WEB_DATABASE_URL",
    }
    web_payload: dict[str, Any] = {}
    for field_name, env_key in web_field_key_map.items():
        if env_key not in merged_env:
            continue
        raw_val = merged_env[env_key]
        if raw_val == "":
            if field_name == "database_url":
                web_payload[field_name] = None
            continue
        if field_name == "cors_allow_origins":
            web_payload[field_name] = json.loads(raw_val)
        else:
            web_payload[field_name] = raw_val

    try:
        WebServerSettings(_env_file=None, **web_payload)  # type: ignore[call-arg]
    except ValidationError as exc:
        errors.extend(_collect_pydantic_errors(exc, web_field_key_map, "NESTOR_WEB_ENVIRONMENT"))

    # 3. Validation against core.config.database.DatabaseConfig & PostgreSQL port
    db_url = merged_env.get("NESTOR_WEB_DATABASE_URL", "").strip()
    if db_url:
        try:
            DatabaseConfig(url=db_url)
        except ValidationError as exc:
            errors.extend(
                _collect_pydantic_errors(
                    exc, {"url": "NESTOR_WEB_DATABASE_URL"}, "NESTOR_WEB_DATABASE_URL"
                )
            )

    pg_port_raw = merged_env.get("POSTGRES_PORT", "").strip()
    if pg_port_raw:
        pg_port = int(pg_port_raw)
        if not 1 <= pg_port <= 65535:
            errors.append(
                EnvFieldError(key="POSTGRES_PORT", message="Port must be between 1 and 65535.")
            )

    # 4. Validation against core.config.compiler.TectonicConfig & core.config.audio.FFmpegConfig
    tectonic_timeout_raw = merged_env.get("TECTONIC_TIMEOUT", "").strip()
    if tectonic_timeout_raw:
        try:
            TectonicConfig(timeout=float(tectonic_timeout_raw))
        except ValidationError as exc:
            errors.extend(
                _collect_pydantic_errors(exc, {"timeout": "TECTONIC_TIMEOUT"}, "TECTONIC_TIMEOUT")
            )

    ffmpeg_timeout_raw = merged_env.get("FFMPEG_TIMEOUT", "").strip()
    if ffmpeg_timeout_raw:
        try:
            FFmpegConfig(timeout=float(ffmpeg_timeout_raw))
        except ValidationError as exc:
            errors.extend(
                _collect_pydantic_errors(exc, {"timeout": "FFMPEG_TIMEOUT"}, "FFMPEG_TIMEOUT")
            )

    # 5. Validation against core.config.telemetry.LangfuseConfig
    langfuse_kwargs: dict[str, Any] = {}
    if "LANGFUSE_ENABLED" in merged_env and merged_env["LANGFUSE_ENABLED"].strip():
        langfuse_kwargs["enabled"] = _parse_bool_strict(merged_env["LANGFUSE_ENABLED"])
    if merged_env.get("LANGFUSE_PUBLIC_KEY", "").strip():
        langfuse_kwargs["public_key"] = SecretStr(merged_env["LANGFUSE_PUBLIC_KEY"].strip())
    if merged_env.get("LANGFUSE_SECRET_KEY", "").strip():
        langfuse_kwargs["secret_key"] = SecretStr(merged_env["LANGFUSE_SECRET_KEY"].strip())
    if "LANGFUSE_HOST" in merged_env:
        langfuse_kwargs["host"] = merged_env["LANGFUSE_HOST"].strip()

    try:
        LangfuseConfig(**langfuse_kwargs)
    except ValidationError as exc:
        langfuse_key_map = {
            "enabled": "LANGFUSE_ENABLED",
            "public_key": "LANGFUSE_PUBLIC_KEY",
            "secret_key": "LANGFUSE_SECRET_KEY",
            "host": "LANGFUSE_HOST",
        }
        errors.extend(_collect_pydantic_errors(exc, langfuse_key_map, "LANGFUSE_HOST"))

    # 6. Frontend port range validation
    frontend_port_raw = merged_env.get("FRONTEND_PORT", "").strip()
    if frontend_port_raw:
        frontend_port = int(frontend_port_raw)
        if not 1 <= frontend_port <= 65535:
            errors.append(
                EnvFieldError(key="FRONTEND_PORT", message="Port must be between 1 and 65535.")
            )

    if errors:
        raise EnvValidationError(errors)


def atomic_write_text(target: Path, content: str) -> None:
    """Atomically write text to ``target`` using a same-directory temp file and ``os.replace``."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
            newline="",
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(content)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        tmp_path.replace(target)
    except BaseException:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


class EnvService:
    """Service managing safe reads, secret masking, dry-run validation, and atomic .env writes."""

    def __init__(self, env_path: Path | str = Path(".env")) -> None:
        self._env_path = Path(env_path)

    @property
    def env_path(self) -> Path:
        """Return the managed .env file path."""
        return self._env_path

    @property
    def backup_path(self) -> Path:
        """Return the sibling .env.bak backup file path."""
        return self._env_path.with_name(f"{self._env_path.name}.bak")

    def _read_raw_document(self) -> tuple[EnvDocument, str]:
        if not self._env_path.exists():
            return EnvDocument.parse(""), ""
        raw_text = self._env_path.read_text(encoding="utf-8")
        return EnvDocument.parse(raw_text), raw_text

    def _build_snapshot(self, env_values: dict[str, str]) -> EnvSnapshot:
        entries: list[EnvEntryRead] = []
        groups: dict[EnvGroup, list[EnvEntryRead]] = {group: [] for group in EnvGroup}

        for meta in ENV_METADATA_LIST:
            raw_val = env_values.get(meta.key)
            if meta.type == EnvVarType.SECRET:
                is_set, masked_val = _mask_entry_value(meta, raw_val)
                entry = EnvEntryRead(
                    key=meta.key,
                    group=meta.group,
                    type=meta.type,
                    reload_policy=meta.reload_policy,
                    description=meta.description,
                    options=list(meta.options) if meta.options else None,
                    is_set=is_set,
                    value=None,
                    masked_value=masked_val,
                )
            else:
                is_set = raw_val is not None and raw_val != ""
                entry = EnvEntryRead(
                    key=meta.key,
                    group=meta.group,
                    type=meta.type,
                    reload_policy=meta.reload_policy,
                    description=meta.description,
                    options=list(meta.options) if meta.options else None,
                    is_set=is_set,
                    value=raw_val,
                    masked_value=None,
                )
            entries.append(entry)
            groups[meta.group].append(entry)

        return EnvSnapshot(
            env_file_exists=self._env_path.exists(),
            backup_exists=self.backup_path.exists(),
            entries=entries,
            groups=groups,
        )

    def read_env(self) -> EnvSnapshot:
        """Read and group .env variables with secret values masked."""
        doc, _ = self._read_raw_document()
        return self._build_snapshot(doc.to_dict())

    def update_env(self, updates: dict[str, str | None]) -> EnvUpdateResult:
        """Validate and atomically apply .env updates while preserving formatting and secrets."""
        doc, existing_raw = self._read_raw_document()
        current_values = doc.to_dict()

        # Validate unknown keys upfront before secret resolution
        unknown_keys = sorted(key for key in updates if key not in ENV_REGISTRY)
        if unknown_keys:
            raise EnvValidationError(
                [
                    EnvFieldError(key=key, message="Unknown environment variable.")
                    for key in unknown_keys
                ]
            )

        effective_updates: dict[str, str] = {}
        for key, incoming_val in updates.items():
            if incoming_val is None:
                continue
            meta = ENV_REGISTRY[key]
            existing_val = current_values.get(key)
            if meta.type == EnvVarType.SECRET:
                _, current_masked = _mask_entry_value(meta, existing_val)
                # Avoid overwriting secret if client sent back the masked representation
                if current_masked is not None and incoming_val == current_masked:
                    continue
            if existing_val == incoming_val:
                continue
            effective_updates[key] = incoming_val

        merged_env = dict(current_values)
        merged_env.update(effective_updates)

        validate_env_dry_run(merged_env, set(effective_updates.keys()))

        updated_keys = sorted(effective_updates.keys())
        if not updated_keys:
            return EnvUpdateResult(
                updated_keys=[],
                restart_required=False,
                backup_created=False,
                snapshot=self._build_snapshot(current_values),
            )

        updated_doc = doc.apply_updates(effective_updates)
        rendered = updated_doc.render()

        backup_created = False
        if self._env_path.exists():
            atomic_write_text(self.backup_path, existing_raw)
            backup_created = True

        atomic_write_text(self._env_path, rendered)

        restart_required = any(
            ENV_REGISTRY[key].reload_policy == ReloadPolicy.RESTART_REQUIRED for key in updated_keys
        )
        return EnvUpdateResult(
            updated_keys=updated_keys,
            restart_required=restart_required,
            backup_created=backup_created,
            snapshot=self._build_snapshot(updated_doc.to_dict()),
        )
