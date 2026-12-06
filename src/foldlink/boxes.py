"""WP1: bounding-box features from segmentation masks.

A mask is binarised (any channel > ``THRESHOLD``; ClinicDB masks are RGB with
anti-aliased edges), split into 4-connected components, and components smaller than
``MIN_FRAC`` of the image are dropped as speckle. The largest remaining component is the
*primary* box. All geometry is relative to the image size so datasets with different
resolutions are comparable; ``aspect`` and ``fill`` are in pixel units.

An image with no component left has ``n_boxes == 0`` and NaN box features.

    uv run python -m foldlink.boxes [dataset ...]   # writes data/features/box_<name>.csv
"""

import math
import sys
from collections import Counter

import numpy as np
from PIL import Image
from scipy import ndimage

from foldlink import tables
from foldlink.data import LOADERS, ImageRecord, load_dataset

THRESHOLD = 127
MIN_FRAC = 0.001

BOX_KEYS = (
    "x0", "y0", "x1", "y1",  # primary box corners, x1/y1 exclusive
    "w", "h", "box_area",
    "aspect",  # width / height in pixels
    "fill",  # mask pixels / box pixels
    "cx", "cy",  # box centre
    "dx", "dy",  # centre offset from image centre
    "center_dist",
)  # fmt: skip


def binarize(mask: np.ndarray) -> np.ndarray:
    if mask.ndim == 3:
        mask = mask.max(axis=2)
    return mask > THRESHOLD


def components(
    binary: np.ndarray, min_frac: float = MIN_FRAC
) -> list[tuple[tuple[slice, slice], int]]:
    """Kept components as ``(bounding slices, pixel count)``, largest first."""
    labels, n = ndimage.label(binary)
    if n == 0:
        return []
    sizes = np.bincount(labels.ravel(), minlength=n + 1)[1:]
    slices = ndimage.find_objects(labels)
    kept = [
        (slices[i], int(sizes[i]))
        for i in range(n)
        if sizes[i] >= min_frac * binary.size
    ]
    return sorted(kept, key=lambda c: -c[1])


def box_features(mask: np.ndarray, min_frac: float = MIN_FRAC) -> dict[str, float]:
    binary = binarize(mask)
    height, width = binary.shape
    comps = components(binary, min_frac)
    feats: dict[str, float] = {
        "n_boxes": len(comps),
        "mask_frac": sum(size for _, size in comps) / binary.size,
    }
    if not comps:
        return feats | dict.fromkeys(BOX_KEYS, math.nan)

    (rows, cols), size = comps[0]
    box_w, box_h = cols.stop - cols.start, rows.stop - rows.start
    x0, x1 = cols.start / width, cols.stop / width
    y0, y1 = rows.start / height, rows.stop / height
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    dx, dy = cx - 0.5, cy - 0.5
    return feats | {
        "x0": x0, "y0": y0, "x1": x1, "y1": y1,
        "w": x1 - x0, "h": y1 - y0, "box_area": (x1 - x0) * (y1 - y0),
        "aspect": box_w / box_h,
        "fill": size / (box_w * box_h),
        "cx": cx, "cy": cy, "dx": dx, "dy": dy,
        "center_dist": math.hypot(dx, dy),
    }  # fmt: skip


def extract(records: list[ImageRecord], min_frac: float = MIN_FRAC) -> list[dict]:
    rows = []
    for r in records:
        mask = np.asarray(Image.open(r.mask_path))
        rows.append(
            {"dataset": r.dataset, "image_id": r.image_id, "group_id": r.group_id}
            | box_features(mask, min_frac)
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    names = (argv if argv is not None else sys.argv[1:]) or list(LOADERS)
    for name in names:
        records = load_dataset(name)
        rows = extract(records)
        out = tables.FEATURES_DIR / f"box_{name}.csv"
        tables.write(
            out,
            rows,
            params={"dataset": name, "threshold": THRESHOLD, "min_frac": MIN_FRAC},
            inputs=[r.mask_path for r in records],
        )
        counts = dict(sorted(Counter(int(row["n_boxes"]) for row in rows).items()))
        print(f"{name}: {len(rows)} images, boxes per image {counts} -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
