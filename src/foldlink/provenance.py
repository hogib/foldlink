"""Provenance records for anything that writes data: argv, parameters, commit, versions,
input hashes."""

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from collections.abc import Sequence
from pathlib import Path

PACKAGES = ("foldlink", "kagglehub", "lightgbm", "numpy", "scikit-learn", "matplotlib")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], capture_output=True, text=True, check=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip()


def _versions() -> dict[str, str | None]:
    found: dict[str, str | None] = {}
    for name in PACKAGES:
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            found[name] = None
    return found


def record(params: dict, inputs: Sequence[Path] = ()) -> dict:
    status = _git("status", "--porcelain")
    return {
        "created": datetime.now(timezone.utc).isoformat(),
        "argv": sys.argv,
        "params": params,
        "commit": _git("rev-parse", "HEAD"),
        "dirty": None if status is None else bool(status),
        "python": platform.python_version(),
        "packages": _versions(),
        "inputs": {str(p): sha256(p) for p in inputs},
    }


def write(path: Path, params: dict, inputs: Sequence[Path] = ()) -> None:
    path.write_text(json.dumps(record(params, inputs), indent=2, default=str) + "\n")
