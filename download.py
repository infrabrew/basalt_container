#!/usr/bin/env python3
"""Download `.basalt` model files from Hugging Face into a local models directory.

This CLI tool wraps the official Hugging Face CLI (`hf` or `huggingface-cli`) to
download a specific model file from a Hugging Face repository into `$PWD/models/`
by default (overridable via `--models-dir` or `BASALT_MODELS_DIR`).

Key behaviors:
    - Accepts repository ID and filename dynamically via `argparse` (no hardcoded models).
    - Validates inputs to prevent CLI flag injection and directory traversal.
    - Handles same-name file collisions with non-blocking fault tolerance: if a file
      with the same name already exists, a warning is logged and the download is
      skipped instead of prompting, overwriting, or aborting execution.
    - Optionally restarts a Docker Compose stack (`--restart`) after completion.

Environment variables:
    BASALT_MODELS_DIR: Overrides the default download directory (`$PWD/models`).
    BASALT_COMPOSE_DIR: Overrides the default Docker Compose directory (`/opt/basalt`).

Usage examples:
    python download.py jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt
    python download.py jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --restart
    python download.py owner/repo model.basalt --models-dir /data/models

Requires:
    Python 3.9+ and `huggingface_hub[cli]` (`hf` or `huggingface-cli` in `PATH`).
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Final

# Matches standard Hugging Face repo identifiers of the form "<owner>/<repo>".
REPO_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")

# Conversion factor for displaying downloaded file sizes in gibibytes (GiB).
BYTES_PER_GIB: Final[int] = 1024**3


def validate_repo(value: str) -> str:
    """Validate that a CLI argument is a safe Hugging Face repository ID.

    Args:
        value: Raw repository string supplied on the command line.

    Returns:
        The validated repository string (e.g., ``"jesdga/Qwen4-35B-A3B-Basalt"``).

    Raises:
        argparse.ArgumentTypeError: If ``value`` does not match ``owner/repo`` or
            starts with ``-`` (which could be misinterpreted as a CLI flag).
    """
    if not REPO_RE.fullmatch(value) or value.startswith("-"):
        raise argparse.ArgumentTypeError(
            f"Invalid Hugging Face repo ID: {value!r} (expected 'owner/repo')."
        )
    return value


def validate_filename(value: str) -> str:
    """Validate that a CLI argument is a safe relative filename within the repo.

    Rejects empty strings, leading dashes (CLI option injection), newlines,
    absolute paths, and ``..`` path segments (directory traversal).

    Args:
        value: Raw filename or relative path inside the Hugging Face repository.

    Returns:
        The validated filename string.

    Raises:
        argparse.ArgumentTypeError: If ``value`` fails any safety check.
    """
    path: Path = Path(value)
    if (
        not value
        or value.startswith("-")
        or any(ch in value for ch in ("\r", "\n"))
        or path.is_absolute()
        or ".." in path.parts
    ):
        raise argparse.ArgumentTypeError(f"Invalid model filename: {value!r}")
    return value


def find_hf_cli() -> str:
    """Locate the Hugging Face CLI executable in the system ``PATH``.

    Checks for the newer ``hf`` binary first, then falls back to the legacy
    ``huggingface-cli`` binary. Exits the process with status ``1`` if neither
    is installed.

    Returns:
        Absolute path to the discovered CLI binary.
    """
    for binary in ("hf", "huggingface-cli"):
        if path := shutil.which(binary):
            return path

    print(
        "ERROR: Neither 'hf' nor 'huggingface-cli' found in PATH.\n"
        'Install with: pip install -U "huggingface_hub[cli]"',
        file=sys.stderr,
    )
    sys.exit(1)


def build_parser(default_models_dir: Path, default_compose_dir: Path) -> argparse.ArgumentParser:
    """Construct and configure the command-line argument parser.

    Args:
        default_models_dir: Default target directory for downloaded model files.
        default_compose_dir: Default directory containing ``docker-compose.yml``
            used when ``--restart`` is enabled.

    Returns:
        A configured ``argparse.ArgumentParser`` instance.
    """
    parser = argparse.ArgumentParser(
        description="Download .basalt models from Hugging Face into ./models/."
    )
    parser.add_argument(
        "repo",
        type=validate_repo,
        help="Hugging Face repo ID (e.g., jesdga/Qwen4-35B-A3B-Basalt).",
    )
    parser.add_argument(
        "filename",
        type=validate_filename,
        help="Exact .basalt filename inside the repo (e.g., Qwen4-35B-A3B-NVFP4.basalt).",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=default_models_dir,
        help="Target directory for .basalt files (default: $PWD/models).",
    )
    parser.add_argument(
        "--compose-dir",
        type=Path,
        default=default_compose_dir,
        help="Directory for 'docker compose up -d' when using --restart (default: /opt/basalt).",
    )
    parser.add_argument(
        "--restart",
        action="store_true",
        help="Run 'docker compose up -d' in --compose-dir after downloading.",
    )
    return parser


def download_model(repo: str, filename: str, models_dir: Path) -> Path | None:
    """Download a model file from Hugging Face with non-blocking collision handling.

    Verifies that the resolved output path stays within ``models_dir``. If a file
    or symlink with the same name already exists, catches ``FileExistsError``,
    logs a warning to ``stderr``, and returns ``None`` without overwriting or
    blocking for interactive input.

    Args:
        repo: Validated Hugging Face repository ID (``owner/repo``).
        filename: Validated relative filename inside the repository.
        models_dir: Resolved local directory where the model should be stored.

    Returns:
        The resolved ``Path`` to the newly downloaded file, or ``None`` if the
        download was skipped because a file with the same name already existed.

    Raises:
        ValueError: If the resolved target path escapes ``models_dir``.
    """
    # Resolve the final destination and enforce strict directory containment
    # as defense-in-depth against symlink or path-traversal escapes.
    raw_target: Path = models_dir / filename
    target_file: Path = raw_target.resolve()
    if not target_file.is_relative_to(models_dir):
        raise ValueError("Filename must resolve inside --models-dir.")

    # Non-blocking fault tolerance: raise and catch FileExistsError when a
    # file or symlink (including broken symlinks) already occupies the target path.
    try:
        if raw_target.is_symlink() or target_file.exists():
            raise FileExistsError(f"File already exists at {target_file}")
    except FileExistsError as exc:
        print(f"[warn] {exc} — skipping download.", file=sys.stderr)
        return None

    # Only require the HF CLI when an actual download is needed.
    hf_bin: str = find_hf_cli()
    cmd: list[str] = [
        hf_bin,
        "download",
        repo,
        filename,
        "--local-dir",
        str(models_dir),
    ]
    print(f"[run] {shlex.join(cmd)}")

    # Invoke the CLI directly as an argument list (no shell=True) to prevent shell injection.
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as exc:
        print(f"ERROR: Download failed with exit code {exc.returncode}", file=sys.stderr)
        sys.exit(exc.returncode)

    # Confirm the expected artifact actually landed on disk before reporting success.
    if not target_file.is_file():
        print(f"ERROR: Expected file not found at {target_file}", file=sys.stderr)
        sys.exit(1)

    size_gib: float = target_file.stat().st_size / BYTES_PER_GIB
    print(f"[ok] Downloaded {target_file} ({size_gib:.2f} GiB)")
    return target_file


def restart_compose(compose_dir: Path) -> None:
    """Restart the Docker Compose services in the specified directory.

    Args:
        compose_dir: Directory containing the Docker Compose configuration.
    """
    if not compose_dir.is_dir():
        print(f"ERROR: Compose directory not found: {compose_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"[run] docker compose up -d (in {compose_dir})")
    try:
        subprocess.run(["docker", "compose", "up", "-d"], cwd=compose_dir, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        print(f"ERROR: docker compose failed: {exc}", file=sys.stderr)
        sys.exit(1)


def main() -> None:
    """Parse CLI arguments, prepare the models directory, download, and optionally restart."""
    # Derive defaults from environment variables when set; otherwise fall back
    # to $PWD/models for model storage and /opt/basalt for Docker Compose.
    default_models_dir: Path = (
        Path(env_dir)
        if (env_dir := os.getenv("BASALT_MODELS_DIR"))
        else Path.cwd() / "models"
    )
    default_compose_dir: Path = Path(os.getenv("BASALT_COMPOSE_DIR", "/opt/basalt"))

    parser: argparse.ArgumentParser = build_parser(default_models_dir, default_compose_dir)
    args: argparse.Namespace = parser.parse_args()

    # Normalize the models directory and create it (including parents) if missing.
    models_dir: Path = args.models_dir.resolve()
    try:
        models_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        print(f"ERROR: Could not create models directory {models_dir}: {exc}", file=sys.stderr)
        sys.exit(1)

    # Attempt download; skips cleanly if a same-name file already exists.
    try:
        download_model(args.repo, args.filename, models_dir)
    except ValueError as exc:
        parser.error(str(exc))

    # Restart services if requested (still runs even if the download was skipped).
    if args.restart:
        restart_compose(args.compose_dir)


if __name__ == "__main__":
    main()
