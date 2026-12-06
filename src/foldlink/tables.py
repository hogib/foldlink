"""Write and read per-image feature tables (CSV or ``.npz``) with provenance records."""

import csv
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from foldlink import provenance

FEATURES_DIR = Path("data/features")


def write(
    path: Path, rows: list[dict], params: dict, inputs: Sequence[Path] = ()
) -> None:
    """Write ``rows`` to ``path`` via a temporary name, with ``<path>.provenance.json``.

    Raises on an empty table, so callers never leave an empty output behind.
    """
    if not rows:
        raise ValueError(f"refusing to write empty table {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.partial")
    with open(tmp, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    provenance.write(path.with_name(f"{path.name}.provenance.json"), params, inputs)
    tmp.rename(path)


def write_arrays(
    path: Path, arrays: dict[str, np.ndarray], params: dict, inputs: Sequence[Path] = ()
) -> None:
    """Write arrays sharing a first axis (one row per image) to an ``.npz`` file, via a
    temporary name, with ``<path>.provenance.json``. Raises on zero rows."""
    lengths = {len(a) for a in arrays.values()}
    if len(lengths) != 1:
        raise ValueError(f"arrays for {path} differ in length: {lengths}")
    if lengths == {0}:
        raise ValueError(f"refusing to write empty arrays {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.partial")
    with open(tmp, "wb") as f:  # a file object stops np.savez appending ".npz"
        np.savez_compressed(f, **arrays)
    provenance.write(path.with_name(f"{path.name}.provenance.json"), params, inputs)
    tmp.rename(path)


def read_arrays(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {k: data[k] for k in data.files}


KEY_COLUMNS = ("dataset", "image_id")


def read(path: Path) -> list[dict]:
    """Read a table back. Key columns stay strings; other numeric strings become
    floats, and empty cells (``None`` when written) become NaN."""
    with open(path, newline="") as f:
        return [
            {k: v if k in KEY_COLUMNS else _parse(v) for k, v in row.items()}
            for row in csv.DictReader(f)
        ]


def _parse(value: str):
    if value == "":
        return math.nan
    try:
        return float(value)
    except ValueError:
        return value
