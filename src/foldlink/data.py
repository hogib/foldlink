"""Load image/mask records from the supported datasets.

Every loader returns one ``ImageRecord`` per image, sorted by numeric frame id. Loaders
check that every listed file exists and raise instead of returning a partial dataset.
"""

import csv
import re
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


def load_far(root: Path) -> list[ImageRecord]:
    """FAR-POLYP-SEG (Zenodo 10.5281/zenodo.20284781), extracted to ``root/Dataset``.

    Only the polyp frames with masks are used (``Patient<N>/Polyp`` with the mask of the
    same name in ``Patient<N>/BinaryMask``); the group is the patient number. Image ids
    are 1, 2, ... in order of (patient, file name), so they sort as integers like the
    other datasets.
    """
    base = root / "Dataset"
    found = []
    for patient in base.glob("Patient*"):
        m = re.fullmatch(r"Patient(\d+)", patient.name)
        if m and patient.is_dir():
            found += [(int(m.group(1)), image) for image in (patient / "Polyp").glob("*.jpg")]
    found.sort(key=lambda x: (x[0], x[1].name))
    records = [
        ImageRecord(
            dataset="far-polyp-seg",
            image_id=str(k + 1),
            image_path=image,
            mask_path=image.parent.parent / "BinaryMask" / image.name,
            group_id=patient,
        )
        for k, (patient, image) in enumerate(found)
    ]
    return _checked(records, root)


LOADERS = {
    "cvc-clinicDB": load_clinicdb,
    "cvc-colonDB": load_colondb,
    "far-polyp-seg": load_far,
}
GATED = frozenset({"far-polyp-seg"})  # not even loaded before its freeze


def load_dataset(name: str, data_dir: Path = DATA_DIR) -> list[ImageRecord]:
    """Load a dataset by name from ``data_dir/<name>``."""
    try:
        loader = LOADERS[name]
    except KeyError:
        raise ValueError(f"unknown dataset {name!r}; known: {sorted(LOADERS)}") from None
    if name in GATED:
        from foldlink import freeze

        freeze.require(name)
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
