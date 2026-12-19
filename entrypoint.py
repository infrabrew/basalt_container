#!/usr/bin/env python3
import json
import os
import re
import shlex
import sys
from pathlib import Path

_PART_RE = re.compile(r"^(.*)-(\d{2})\.basalt$")


def parse_bool(val: str) -> bool:
    return val.strip().lower() in {"1", "true", "yes", "on"}


def alias_for(path: Path) -> str:
    m = _PART_RE.match(path.name)
    return m.group(1) if m else path.stem


def discover_models(models_dir: Path, primary_name: str) -> list[Path]:
    """Return ordered list of top-level .basalt model paths (primary first)."""
    discovered: list[Path] = []
    if models_dir.is_dir():
        for entry in sorted(models_dir.iterdir(), key=lambda p: p.name.lower()):
            if entry.suffix != ".basalt":
                continue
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
            m = _PART_RE.match(entry.name)
            if m and m.group(2) != "01":
                continue
            discovered.append(entry)

    if not primary_name:
        return discovered

    primary = Path(primary_name)
    if not primary.is_absolute():
        primary = models_dir / primary

    # Put BASALT_MODEL first so it loads by default (unless BASALT_LAZY=true)
    ordered: list[Path] = []
    if primary.is_file():
        ordered.append(primary)
    else:
        print(
            f"[entrypoint] WARN: BASALT_MODEL={primary} not found; using discovered models.",
            file=sys.stderr,
            flush=True,
        )

    seen = {p.resolve() for p in ordered}
    for p in discovered:
        rp = p.resolve()
        if rp not in seen:
            ordered.append(p)
            seen.add(rp)
    return ordered


def build_config() -> Path:
    custom_cfg = os.getenv("BASALT_CONFIG_FILE", "").strip()
    if custom_cfg and Path(custom_cfg).is_file():
        print(f"[entrypoint] Using custom config: {custom_cfg}", flush=True)
        return Path(custom_cfg)

    models_dir = Path(os.getenv("BASALT_MODELS_DIR", "/models"))
    model_name = os.getenv("BASALT_MODEL", "").strip()
    auto_discover = parse_bool(os.getenv("BASALT_AUTO_DISCOVER", "false"))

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
        p = Path(model_name)
        model_paths = [p if p.is_absolute() else (models_dir / p)]

    # Build deduplicated model entries
    models: list[dict] = []
    used_aliases: set[str] = set()
    for p in model_paths:
        base_alias = alias_for(p)
        alias = base_alias
        n = 2
        while alias in used_aliases:
            alias = f"{base_alias}-{n}"
            n += 1
        used_aliases.add(alias)

        entry: dict = {"model": str(p)}
        if len(model_paths) > 1:
            entry["alias"] = alias
        models.append(entry)

    # Shared engine/model defaults (in top-level "engine", flags unsupported by a
    # particular model architecture are skipped automatically by Basalt v0.8.0)
    engine_cfg: dict = {}
    if gpu := os.getenv("BASALT_GPU", "").strip():
        engine_cfg["gpu"] = gpu
    if gpu_mode := os.getenv("BASALT_GPU_MODE", "").strip():
        engine_cfg["gpu-mode"] = gpu_mode
    if kv := os.getenv("BASALT_KV", "").strip():
        engine_cfg["kv"] = kv
    if max_ctx := os.getenv("BASALT_MAX_CONTEXT", "").strip():
        engine_cfg["max-context"] = int(max_ctx)
    if vision := os.getenv("BASALT_VISION", "").strip():
        engine_cfg["vision"] = int(vision) if vision.isdigit() else vision
    if relaxed := os.getenv("BASALT_RELAXED_DRAFTING", "").strip():
        engine_cfg["relaxed-drafting"] = float(relaxed)
    if max_run := (os.getenv("BASALT_MAX_RUNNING", "").strip() or os.getenv("BASALT_SLOTS", "").strip()):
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

    # Server-level settings
    server_cfg: dict = {
        "host": os.getenv("BASALT_HOST", "0.0.0.0"),
        "port": int(os.getenv("BASALT_PORT", "8080")),
    }
    if lazy := os.getenv("BASALT_LAZY", "").strip():
        server_cfg["lazy"] = parse_bool(lazy)
    if model_cache := os.getenv("BASALT_MODEL_CACHE_MIB", "").strip():
        server_cfg["model-cache-mib"] = int(model_cache)

    config: dict = {
        "version": 2,
        "models": models,
        "server": server_cfg,
    }
    if engine_cfg:
        config["engine"] = engine_cfg

    out_path = Path("/tmp/basalt_config.json")
    out_path.write_text(json.dumps(config, indent=2))
    print(f"[entrypoint] Generated {out_path}:\n{json.dumps(config, indent=2)}", flush=True)
    return out_path


def main() -> None:
    cfg_path = build_config()

    cmd = [
        "/opt/basalt/bin/basalt",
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

    if extra := os.getenv("BASALT_EXTRA_ARGS", "").strip():
        cmd.extend(shlex.split(extra))

    cmd.extend(sys.argv[1:])

    print(f"[entrypoint] Exec: {shlex.join(cmd)}", flush=True)
    os.execvp(cmd[0], cmd)


if __name__ == "__main__":
    main()
