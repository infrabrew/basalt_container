"""Configuration management for the Basalt context-optimization proxy sidecar.

All runtime parameters are loaded from environment variables and validated at
startup so misconfigured thresholds or upstream URLs fail fast before traffic
is accepted.
"""

from __future__ import annotations

import os
from enum import Enum
from pathlib import Path
from urllib.parse import urlparse

from pydantic import BaseModel, Field, SecretStr, field_validator, model_validator


class CompactionMode(str, Enum):
    """Supported soft-trigger compaction strategies."""

    HYBRID = "hybrid"
    TRIM_TOOLS = "trim_tools"
    SUMMARIZE = "summarize"
    SLIDING_WINDOW = "sliding_window"


def _parse_bool(raw: str | None, default: bool) -> bool:
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int(raw: str | None, default: int, name: str) -> int:
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}") from exc


def _parse_float(raw: str | None, default: float, name: str) -> float:
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a float, got {raw!r}") from exc


def _load_secret_env(var_name: str, file_var_name: str) -> SecretStr:
    """Load a secret from a Docker secret file (`*_FILE`) or fallback env var."""
    secret_file = os.getenv(file_var_name, "").strip()
    if secret_file:
        path = Path(secret_file)
        if not path.is_file():
            raise ValueError(f"{file_var_name}={secret_file!r} does not exist or is not a file")
        return SecretStr(path.read_text(encoding="utf-8").strip())
    return SecretStr(os.getenv(var_name, "").strip())


class ProxySettings(BaseModel):
    """Validated runtime settings for the Basalt middleware proxy."""

    # Upstream & Docker network integration
    basalt_upstream_url: str = Field(default="http://basalt:8080")
    basalt_network_name: str = Field(default="basalt_default")
    basalt_api_key: SecretStr = Field(default_factory=lambda: SecretStr(""))

    # Context window & tokenizer
    max_context_tokens: int = Field(default=131072, gt=0)
    tokenizer_path: str = Field(default="")
    auto_detect_context: bool = Field(default=True)

    # Pruning & watermark compaction thresholds
    enable_pruning: bool = Field(default=True)
    keep_recent_turns: int = Field(default=4, ge=0)
    soft_trigger_ratio: float = Field(default=0.75, gt=0.0, le=1.0)
    hard_trigger_ratio: float = Field(default=0.90, gt=0.0, le=1.0)
    target_ratio: float = Field(default=0.50, gt=0.0, lt=1.0)
    compaction_mode: CompactionMode = Field(default=CompactionMode.HYBRID)
    max_tool_dump_chars: int = Field(default=12000, ge=512)

    # Networking, timeouts, DoS bounds & logging
    request_timeout: float = Field(default=300.0, gt=0.0)
    startup_probe_timeout: float = Field(default=5.0, gt=0.0)
    max_request_body_bytes: int = Field(default=10 * 1024 * 1024, gt=0)
    max_response_body_bytes: int = Field(default=20 * 1024 * 1024, gt=0)
    max_json_depth: int = Field(default=64, ge=8, le=256)
    max_concurrent_optimizations: int = Field(default=16, ge=1, le=256)
    proxy_host: str = Field(default="0.0.0.0")
    proxy_port: int = Field(default=8081, ge=1, le=65535)
    log_level: str = Field(default="INFO")

    @field_validator("basalt_upstream_url")
    @classmethod
    def _validate_upstream_url(cls, value: str) -> str:
        cleaned = value.strip().rstrip("/")
        parsed = urlparse(cleaned)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError(
                f"BASALT_UPSTREAM_URL must be a valid http(s) URL with a host, got {value!r}"
            )
        if parsed.username or parsed.password:
            raise ValueError(
                "BASALT_UPSTREAM_URL must not embed credentials; use BASALT_API_KEY instead"
            )
        if parsed.query or parsed.fragment:
            raise ValueError("BASALT_UPSTREAM_URL must not include query parameters or fragments")
        return cleaned

    @field_validator("log_level")
    @classmethod
    def _validate_log_level(cls, value: str) -> str:
        normalized = value.strip().upper()
        valid = {"CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG"}
        if normalized not in valid:
            raise ValueError(f"LOG_LEVEL must be one of {sorted(valid)}, got {value!r}")
        return normalized

    @model_validator(mode="after")
    def _validate_watermarks(self) -> "ProxySettings":
        if not (self.target_ratio < self.soft_trigger_ratio < self.hard_trigger_ratio <= 1.0):
            raise ValueError(
                "Watermark ratios must satisfy "
                "0 < TARGET_RATIO < SOFT_TRIGGER_RATIO < HARD_TRIGGER_RATIO <= 1.0 "
                f"(got target={self.target_ratio}, soft={self.soft_trigger_ratio}, "
                f"hard={self.hard_trigger_ratio})"
            )
        return self

    @classmethod
    def from_env(cls) -> "ProxySettings":
        """Load and validate proxy settings from process environment variables."""
        raw_mode = os.getenv("COMPACTION_MODE", CompactionMode.HYBRID.value).strip().lower()
        try:
            mode = CompactionMode(raw_mode)
        except ValueError as exc:
            allowed = [m.value for m in CompactionMode]
            raise ValueError(
                f"COMPACTION_MODE must be one of {allowed}, got {raw_mode!r}"
            ) from exc

        return cls(
            basalt_upstream_url=os.getenv("BASALT_UPSTREAM_URL", "http://basalt:8080"),
            basalt_network_name=os.getenv("BASALT_NETWORK_NAME", "basalt_default").strip()
            or "basalt_default",
            basalt_api_key=_load_secret_env("BASALT_API_KEY", "BASALT_API_KEY_FILE"),
            max_context_tokens=_parse_int(
                os.getenv("MAX_CONTEXT_TOKENS"), 131072, "MAX_CONTEXT_TOKENS"
            ),
            tokenizer_path=os.getenv("TOKENIZER_PATH", "").strip(),
            auto_detect_context=_parse_bool(os.getenv("AUTO_DETECT_CONTEXT"), True),
            enable_pruning=_parse_bool(os.getenv("ENABLE_PRUNING"), True),
            keep_recent_turns=_parse_int(
                os.getenv("KEEP_RECENT_TURNS"), 4, "KEEP_RECENT_TURNS"
            ),
            soft_trigger_ratio=_parse_float(
                os.getenv("SOFT_TRIGGER_RATIO"), 0.75, "SOFT_TRIGGER_RATIO"
            ),
            hard_trigger_ratio=_parse_float(
                os.getenv("HARD_TRIGGER_RATIO"), 0.90, "HARD_TRIGGER_RATIO"
            ),
            target_ratio=_parse_float(
                os.getenv("TARGET_RATIO"), 0.50, "TARGET_RATIO"
            ),
            compaction_mode=mode,
            max_tool_dump_chars=_parse_int(
                os.getenv("MAX_TOOL_DUMP_CHARS"), 12000, "MAX_TOOL_DUMP_CHARS"
            ),
            request_timeout=_parse_float(
                os.getenv("REQUEST_TIMEOUT"), 300.0, "REQUEST_TIMEOUT"
            ),
            startup_probe_timeout=_parse_float(
                os.getenv("STARTUP_PROBE_TIMEOUT"), 5.0, "STARTUP_PROBE_TIMEOUT"
            ),
            max_request_body_bytes=_parse_int(
                os.getenv("MAX_REQUEST_BODY_BYTES"),
                10 * 1024 * 1024,
                "MAX_REQUEST_BODY_BYTES",
            ),
            max_response_body_bytes=_parse_int(
                os.getenv("MAX_RESPONSE_BODY_BYTES"),
                20 * 1024 * 1024,
                "MAX_RESPONSE_BODY_BYTES",
            ),
            max_json_depth=_parse_int(
                os.getenv("MAX_JSON_DEPTH"), 64, "MAX_JSON_DEPTH"
            ),
            max_concurrent_optimizations=_parse_int(
                os.getenv("MAX_CONCURRENT_OPTIMIZATIONS"), 16, "MAX_CONCURRENT_OPTIMIZATIONS"
            ),
            proxy_host=os.getenv("PROXY_HOST", "0.0.0.0").strip() or "0.0.0.0",
            proxy_port=_parse_int(os.getenv("PROXY_PORT"), 8081, "PROXY_PORT"),
            log_level=os.getenv("LOG_LEVEL", "INFO"),
        )
