"""Download the supported datasets from Kaggle into ``data/<name>``.

Needs Kaggle credentials (``~/.kaggle/kaggle.json`` or ``KAGGLE_USERNAME``/``KAGGLE_KEY``).
A dataset whose folder already exists is left alone. Each download goes to a temporary
folder, is checked with the dataset's loader, and is renamed into place only if the
check passes. A ``provenance.json`` is written next to the data.

    uv run python -m foldlink.download [name ...]
"""

import shutil
import sys
from pathlib import Path

import kagglehub

from foldlink import provenance
from foldlink.data import DATA_DIR, LOADERS

HANDLES = {
    "cvc-clinicDB": "balraj98/cvcclinicdb",
    "cvc-colonDB": "longvil/cvc-colondb",
}


def download(name: str, data_dir: Path = DATA_DIR) -> int:
    """Download one dataset; return the number of images it holds."""
    target = data_dir / name
    if target.exists():
        n = len(LOADERS[name](target))
        print(f"{name}: {target} exists, {n} images, skipped", flush=True)
        return n

    tmp = data_dir / f".{name}.partial"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.parent.mkdir(parents=True, exist_ok=True)
    print(f"{name}: downloading {HANDLES[name]} into {tmp}", flush=True)
    kagglehub.dataset_download(HANDLES[name], output_dir=str(tmp))

    n = len(LOADERS[name](tmp))
    provenance.write(tmp / "provenance.json", {"dataset": name, "handle": HANDLES[name]})
    tmp.rename(target)
    print(f"{name}: {n} images in {target}", flush=True)
    return n


def main(argv: list[str] | None = None) -> int:
    names = (argv if argv is not None else sys.argv[1:]) or list(HANDLES)
    unknown = [n for n in names if n not in HANDLES]
    if unknown:
        print(f"unknown dataset(s) {unknown}; known: {list(HANDLES)}", file=sys.stderr)
        return 2
    total = sum(download(n) for n in names)
    return 0 if total > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
