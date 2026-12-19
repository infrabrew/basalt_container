#!/usr/bin/env python3
"""Container entrypoint for generating a Basalt v2 server config and launching `basalt serve`.

This script configures and starts the Basalt inference server using environment
variables (or a user-supplied JSON config file), then replaces the Python process
with `basalt serve` via `os.execvp` so signals (e.g., SIGTERM from Docker) go
directly to the server process.

Configuration modes (evaluated in order):
    1. Custom config: If `BASALT_CONFIG_FILE` points to an existing file, it is
       used as-is without generating a new config.
    2. Auto-discovery: If `BASALT_AUTO_DISCOVER=true`, scans `BASALT_MODELS_DIR`
       for top-level `.basalt` files (registering only `-01.basalt` for multi-part
       model packs) and places `BASALT_MODEL` first if specified.
    3. Single model: Otherwise requires `BASALT_MODEL` (either an absolute path
       or a filename relative to `BASALT_MODELS_DIR`).

Key environment variables:
    Model & config selection:
        BASALT_CONFIG_FILE       Path to an existing Basalt JSON config file.
        BASALT_MODELS_DIR        Directory containing `.basalt` files (default: `/models`).
        BASALT_MODEL             Primary model filename or path.
        BASALT_AUTO_DISCOVER     Auto-discover all `.basalt` models (`true`/`false`).

    Engine defaults (written under top-level `"engine"`):
        BASALT_GPU               GPU device selector.
        BASALT_GPU_MODE          GPU execution mode.
        BASALT_KV                KV cache configuration/quantization.
        BASALT_MAX_CONTEXT       Maximum context length (int).
        BASALT_VISION            Vision mode/resolution (int if numeric, else str).
        BASALT_RELAXED_DRAFTING  Speculative/relaxed drafting threshold (float).
        BASALT_MAX_RUNNING       Max concurrent running requests (int; alias: `BASALT_SLOTS`).
        BASALT_PLE_IO            PLE I/O strategy.
        BASALT_RESIDENT_EXPERTS  Keep MoE experts resident (bool).
        BASALT_VRAM_RESERVE_MIB  VRAM reserve in MiB (int).
        BASALT_RAM_RESERVE_MIB   System RAM reserve in MiB (int).
        BASALT_RESIDENT_BUDGET_GIB Resident memory budget in GiB (float).
        BASALT_POOL_WORKERS      Worker pool thread count (int).
        BASALT_POOL_AFFINITY     CPU affinity specification for worker pool.

    Server & runtime flags:
        BASALT_HOST              Bind address (default: `0.0.0.0`).
        BASALT_PORT              Bind port (default: `8080`).
        BASALT_LAZY              Defer model loading until first request (bool).
        BASALT_MODEL_CACHE_MIB   Model cache budget in MiB (int).
        BASALT_API_KEY           Optional API key passed via `--api-key`.
        BASALT_EXTRA_ARGS        Additional shell-quoted CLI flags appended to `basalt serve`.

Requires:
    Python 3.9+ and `/opt/basalt/bin/basalt` installed in the container image.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import sys
from pathlib import Path
from typing import Any, Final, NoReturn

# Matches multi-part model shard filenames like "MyModel-01.basalt", capturing
# group(1) = base model name ("MyModel") and group(2) = two-digit part index ("01").
_PART_RE: Final[re.Pattern[str]] = re.compile(r"^(.*)-(\d{2})\.basalt$")

# Truthy string literals recognized by parse_bool().
_TRUE_VALUES: Final[frozenset[str]] = frozenset({"1", "true", "yes", "on"})

# Path to the generated runtime JSON config and the Basalt server executable.
_GENERATED_CONFIG_PATH: Final[Path] = Path("/tmp/basalt_config.json")
_BASALT_BIN: Final[str] = "/opt/basalt/bin/basalt"


def parse_bool(val: str) -> bool:
    """Parse a human-friendly boolean environment variable string.

    Args:
        val: Raw string value (e.g., ``"true"``, ``"1"``, ``"yes"``, ``"on"``).

    Returns:
        ``True`` if the trimmed, lowercased value is a recognized truthy token;
        otherwise ``False``.
    """
    return val.strip().lower() in _TRUE_VALUES


def alias_for(path: Path) -> str:
    """Derive a clean model alias from a ``.basalt`` file path.

    For multi-part model packs (e.g., ``Qwen4-01.basalt``), strips the
    ``-01.basalt`` suffix so the alias is ``Qwen4``. For single-file models,
    returns the filename stem without the ``.basalt`` extension.

    Args:
        path: Path to the ``.basalt`` model file.

    Returns:
        The derived model alias string.
    """
    match: re.Match[str] | None = _PART_RE.match(path.name)
    return match.group(1) if match else path.stem


def discover_models(models_dir: Path, primary_name: str) -> list[Path]:
    """Discover top-level ``.basalt`` model files in ``models_dir``.

    Scans ``models_dir`` non-recursively in case-insensitive alphabetical order,
    skipping broken symlinks, non-files, and secondary shards (``-02.basalt``,
    ``-03.basalt``, etc.) of multi-part model packs. If ``primary_name`` is
    provided and exists, it is placed first in the returned list and deduplicated
    by resolved filesystem path.

    Args:
        models_dir: Directory to scan for ``.basalt`` model files.
        primary_name: Optional primary model filename (relative to ``models_dir``)
            or absolute path from ``BASALT_MODEL``.

    Returns:
        An ordered, deduplicated list of ``Path`` objects (primary model first).
    """
    discovered: list[Path] = []
    if models_dir.is_dir():
        for entry in sorted(models_dir.iterdir(), key=lambda p: p.name.lower()):
            if entry.suffix != ".basalt":
                continue

            # Detect dangling symlinks early so we log a clear warning instead of failing later.
            if entry.is_symlink() and not entry.exists():
                print(
                    f"[entrypoint] WARN: Skipping broken symlink {entry}",
                    file=sys.stderr,
                    flush=True,
                )
                continue

            if not entry.is_file():
                continue

            # Multi-part packs: only register part 1 (-01.basalt), skip -02, -03...
            # Basalt automatically discovers the remaining shards alongside part 1.
            match: re.Match[str] | None = _PART_RE.match(entry.name)
            if match and match.group(2) != "01":
                continue

            discovered.append(entry)

    # No explicit primary model requested; return all discovered models in sorted order.
    if not primary_name:
        return discovered

    primary: Path = Path(primary_name)
    if not primary.is_absolute():
        primary = models_dir / primary

    # Put BASALT_MODEL first so Basalt loads it by default (unless BASALT_LAZY=true).
    ordered: list[Path] = []
    if primary.is_file():
        ordered.append(primary)
    else:
        print(
            f"[entrypoint] WARN: BASALT_MODEL={primary} not found; using discovered models.",
            file=sys.stderr,
            flush=True,
        )

    # Deduplicate using resolved paths so symlinks pointing to the same file aren't listed twice.
    seen: set[Path] = {p.resolve() for p in ordered}
    for path in discovered:
        resolved: Path = path.resolve()
        if resolved not in seen:
            ordered.append(path)
            seen.add(resolved)
    return ordered


def build_config() -> Path:
    """Resolve or generate the Basalt JSON configuration file from environment variables.

    If ``BASALT_CONFIG_FILE`` points to an existing file, returns it directly.
    Otherwise builds a Basalt v2 JSON configuration containing ``models``,
    ``server``, and optional ``engine`` blocks, writes it to
    ``/tmp/basalt_config.json``, and prints it for startup visibility.

    Returns:
        Path to the custom or newly generated JSON configuration file.

    Raises:
        SystemExit: Exits with code ``1`` if no models can be resolved.
        ValueError: If a numeric environment variable (e.g., ``BASALT_PORT`` or
            ``BASALT_MAX_CONTEXT``) cannot be parsed as an ``int`` or ``float``.
    """
    # Mode 1: Honor a user-supplied config file verbatim if present.
    custom_cfg: str = os.getenv("BASALT_CONFIG_FILE", "").strip()
    if custom_cfg and Path(custom_cfg).is_file():
        print(f"[entrypoint] Using custom config: {custom_cfg}", flush=True)
        return Path(custom_cfg)

    models_dir: Path = Path(os.getenv("BASALT_MODELS_DIR", "/models"))
    model_name: str = os.getenv("BASALT_MODEL", "").strip()
    auto_discover: bool = parse_bool(os.getenv("BASALT_AUTO_DISCOVER", "false"))

    # Mode 2 vs. Mode 3: Determine the list of model paths to expose.
    model_paths: list[Path]
    if auto_discover:
        model_paths = discover_models(models_dir, model_name)
        if not model_paths:
            print(
                f"[entrypoint] ERROR: BASALT_AUTO_DISCOVER=true but no .basalt files found in {models_dir}.",
                file=sys.stderr,
            )
            sys.exit(1)
    else:
        if not model_name:
            print(
                "[entrypoint] ERROR: Set BASALT_MODEL (filename inside /models), "
                "enable BASALT_AUTO_DISCOVER=true, or set BASALT_CONFIG_FILE.",
                file=sys.stderr,
            )
            sys.exit(1)
        path: Path = Path(model_name)
        model_paths = [path if path.is_absolute() else (models_dir / path)]

    # Build model entries with unique aliases when serving multiple models.
    models: list[dict[str, str]] = []
    used_aliases: set[str] = set()
    for path in model_paths:
        base_alias: str = alias_for(path)
        alias: str = base_alias
        suffix_num: int = 2
        # Disambiguate colliding aliases (e.g., "model", "model-2", "model-3").
        while alias in used_aliases:
            alias = f"{base_alias}-{suffix_num}"
            suffix_num += 1
        used_aliases.add(alias)

        entry: dict[str, str] = {"model": str(path)}
        # Aliases are only needed when more than one model is registered.
        if len(model_paths) > 1:
            entry["alias"] = alias
        models.append(entry)

    # Shared engine/model defaults. In Basalt v0.8.0+, flags in the top-level
    # "engine" block that are unsupported by a specific architecture are skipped automatically.
    engine_cfg: dict[str, str | int | float | bool] = {}
    if gpu := os.getenv("BASALT_GPU", "").strip():
        engine_cfg["gpu"] = gpu
    if gpu_mode := os.getenv("BASALT_GPU_MODE", "").strip():
        engine_cfg["gpu-mode"] = gpu_mode
    if kv := os.getenv("BASALT_KV", "").strip():
        engine_cfg["kv"] = kv
    if max_ctx := os.getenv("BASALT_MAX_CONTEXT", "").strip():
        engine_cfg["max-context"] = int(max_ctx)
    if vision := os.getenv("BASALT_VISION", "").strip():
        # Preserve integer resolution/budget values as int; keep string modes as str.
        engine_cfg["vision"] = int(vision) if vision.isdigit() else vision
    if relaxed := os.getenv("BASALT_RELAXED_DRAFTING", "").strip():
        engine_cfg["relaxed-drafting"] = float(relaxed)
    if max_run := (
        os.getenv("BASALT_MAX_RUNNING", "").strip()
        or os.getenv("BASALT_SLOTS", "").strip()
    ):
        engine_cfg["max-running"] = int(max_run)
    if ple_io := os.getenv("BASALT_PLE_IO", "").strip():
        engine_cfg["ple-io"] = ple_io
    if res_exp := os.getenv("BASALT_RESIDENT_EXPERTS", "").strip():
        engine_cfg["resident-experts"] = parse_bool(res_exp)
    if vram_res := os.getenv("BASALT_VRAM_RESERVE_MIB", "").strip():
        engine_cfg["vram-reserve-mib"] = int(vram_res)
    if ram_res := os.getenv("BASALT_RAM_RESERVE_MIB", "").strip():
        engine_cfg["ram-reserve-mib"] = int(ram_res)
    if res_budget := os.getenv("BASALT_RESIDENT_BUDGET_GIB", "").strip():
        engine_cfg["resident-budget-gib"] = float(res_budget)
    if pool_workers := os.getenv("BASALT_POOL_WORKERS", "").strip():
        engine_cfg["pool-workers"] = int(pool_workers)
    if pool_affinity := os.getenv("BASALT_POOL_AFFINITY", "").strip():
        engine_cfg["pool-affinity"] = pool_affinity

    # Server-level HTTP and model-loading settings.
    server_cfg: dict[str, str | int | bool] = {
        "host": os.getenv("BASALT_HOST", "0.0.0.0"),
        "port": int(os.getenv("BASALT_PORT", "8080")),
    }
    if lazy := os.getenv("BASALT_LAZY", "").strip():
        server_cfg["lazy"] = parse_bool(lazy)
    if model_cache := os.getenv("BASALT_MODEL_CACHE_MIB", "").strip():
        server_cfg["model-cache-mib"] = int(model_cache)

    # Assemble the final Basalt v2 config document.
    config: dict[str, Any] = {
        "version": 2,
        "models": models,
        "server": server_cfg,
    }
    if engine_cfg:
        config["engine"] = engine_cfg

    rendered_json: str = json.dumps(config, indent=2)
    _GENERATED_CONFIG_PATH.write_text(rendered_json, encoding="utf-8")
    print(f"[entrypoint] Generated {_GENERATED_CONFIG_PATH}:\n{rendered_json}", flush=True)
    return _GENERATED_CONFIG_PATH


def redact_cmd_for_log(cmd: list[str]) -> list[str]:
    """Return a copy of ``cmd`` with ``--api-key`` values masked for safe logging.

    Args:
        cmd: Full command argument vector to be executed.

    Returns:
        A new list of CLI tokens with API key values replaced by ``"***"``.
    """
    redacted: list[str] = []
    mask_next: bool = False
    for token in cmd:
        if mask_next:
            redacted.append("***")
            mask_next = False
        elif token == "--api-key":
            redacted.append(token)
            mask_next = True
        elif token.startswith("--api-key="):
            redacted.append("--api-key=***")
        else:
            redacted.append(token)
    return redacted


def main() -> NoReturn:
    """Build the Basalt config and replace the current process with ``basalt serve``.

    Uses ``os.execvp`` so the Basalt server runs directly as PID 1 inside a
    container and properly receives OS signals (e.g., SIGTERM/SIGINT).

    Raises:
        OSError: If the ``basalt`` executable cannot be executed.
    """
    cfg_path: Path = build_config()

    cmd: list[str] = [
        _BASALT_BIN,
        "serve",
        "--config",
        str(cfg_path),
        "--host",
        os.getenv("BASALT_HOST", "0.0.0.0"),
        "--port",
        os.getenv("BASALT_PORT", "8080"),
    ]

    if api_key := os.getenv("BASALT_API_KEY", "").strip():
        cmd.extend(["--api-key", api_key])

    # Split optional extra arguments using POSIX shell lexing rules.
    if extra := os.getenv("BASALT_EXTRA_ARGS", "").strip():
        cmd.extend(shlex.split(extra))

    # Forward any CLI arguments passed directly to the container entrypoint.
    cmd.extend(sys.argv[1:])

    # Log the command with any API key redacted so secrets do not leak to container logs.
    print(f"[entrypoint] Exec: {shlex.join(redact_cmd_for_log(cmd))}", flush=True)
    os.execvp(cmd[0], cmd)


if __name__ == "__main__":
    main()
