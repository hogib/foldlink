"""Load image/mask records from the supported datasets.

Every loader returns one ``ImageRecord`` per image, sorted by numeric frame id. Loaders
check that every listed file exists and raise instead of returning a partial dataset.
"""

import csv
from dataclasses import dataclass
from pathlib import Path

DATA_DIR = Path("data")


@dataclass(frozen=True)
class ImageRecord:
    dataset: str
    image_id: str
    image_path: Path
    mask_path: Path
    # Ground-truth scene (video sequence) when the dataset provides one.
    group_id: int | None


def load_clinicdb(root: Path) -> list[ImageRecord]:
    """CVC-ClinicDB as published on Kaggle (balraj98/cvcclinicdb).

    ``metadata.csv`` lists each frame with its ``sequence_id``. Only the PNG copies are
    used: the TIFF paths in the CSV say ``TIFF/`` but the folder is named ``TIF/``.
    """
    with open(root / "metadata.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    records = [
        ImageRecord(
            dataset="cvc-clinicDB",
            image_id=row["frame_id"],
            image_path=root / row["png_image_path"],
            mask_path=root / row["png_mask_path"],
            group_id=int(row["sequence_id"]),
        )
        for row in rows
    ]
    return _checked(records, root)


def load_colondb(root: Path) -> list[ImageRecord]:
    """CVC-ColonDB as published on Kaggle (longvil/cvc-colondb). No sequence ids."""
    base = root / "CVC-ColonDB"
    records = [
        ImageRecord(
            dataset="cvc-colonDB",
            image_id=image.stem,
            image_path=image,
            mask_path=base / "masks" / image.name,
            group_id=None,
        )
        for image in (base / "images").glob("*.png")
    ]
    return _checked(records, root)


LOADERS = {
    "cvc-clinicDB": load_clinicdb,
    "cvc-colonDB": load_colondb,
}


def load_dataset(name: str, data_dir: Path = DATA_DIR) -> list[ImageRecord]:
    """Load a dataset by name from ``data_dir/<name>``."""
    try:
        loader = LOADERS[name]
    except KeyError:
        raise ValueError(f"unknown dataset {name!r}; known: {sorted(LOADERS)}") from None
    return loader(data_dir / name)


def _checked(records: list[ImageRecord], root: Path) -> list[ImageRecord]:
    if not records:
        raise FileNotFoundError(f"no images found under {root}")
    missing = [
        p for r in records for p in (r.image_path, r.mask_path) if not p.is_file()
    ]
    if missing:
        shown = ", ".join(str(p) for p in missing[:5])
        raise FileNotFoundError(f"{len(missing)} files missing under {root}: {shown}")
    ids = [r.image_id for r in records]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate image ids under {root}")
    return sorted(records, key=lambda r: int(r.image_id))
