"""Write and read the per-image feature tables (CSV plus provenance record)."""

import csv
import math
from collections.abc import Sequence
from pathlib import Path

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
