"""WP2: cheap image-content features for telling scenes apart.

Per image:

- ``dhash``: 64-bit difference hash. The grayscale image is shrunk to 9x8 and each bit
  says whether a pixel is brighter than its left neighbour.
- ``phash``: 64-bit perceptual hash. The 8x8 lowest frequencies of the DCT of a 32x32
  grayscale thumbnail, each bit compared with their median.
- ``hist``: per-channel RGB histogram, ``HIST_BINS`` bins per channel, each channel
  normalised to sum to 1 (shape ``3 * HIST_BINS``).
- ``thumb``: ``THUMB`` x ``THUMB`` grayscale thumbnail in [0, 1], for correlation.

Images are resized whole, black endoscope borders included; every image of a dataset has
the same border, so it does not separate scenes within a dataset.

    uv run python -m foldlink.images [dataset ...]  # writes data/features/image_<name>.npz
"""

import sys

import numpy as np
from PIL import Image
from scipy.fft import dctn

from foldlink import tables
from foldlink.data import GATED, LOADERS, ImageRecord, load_dataset

HASH_SIZE = 8
HIST_BINS = 16
THUMB = 32


def _gray(image: Image.Image, size: tuple[int, int]) -> np.ndarray:
    """Grayscale, resized to ``size`` = (width, height), float in [0, 1]."""
    small = image.convert("L").resize(size, Image.Resampling.BOX)
    return np.asarray(small, dtype=np.float32) / 255


def dhash(image: Image.Image) -> np.ndarray:
    px = _gray(image, (HASH_SIZE + 1, HASH_SIZE))
    return (px[:, 1:] > px[:, :-1]).ravel()


def phash(image: Image.Image) -> np.ndarray:
    freq = dctn(_gray(image, (THUMB, THUMB)), norm="ortho")
    low = freq[:HASH_SIZE, :HASH_SIZE]
    return (low > np.median(low)).ravel()


def histogram(image: Image.Image) -> np.ndarray:
    rgb = np.asarray(image.convert("RGB"), dtype=np.intp)  # uint8 would overflow
    hists = [
        np.bincount(rgb[..., c].ravel() * HIST_BINS // 256, minlength=HIST_BINS)
        for c in range(3)
    ]
    return np.concatenate([h / h.sum() for h in hists]).astype(np.float32)


def thumbnail(image: Image.Image) -> np.ndarray:
    return _gray(image, (THUMB, THUMB))


def image_features(image: Image.Image) -> dict[str, np.ndarray]:
    return {
        "dhash": dhash(image),
        "phash": phash(image),
        "hist": histogram(image),
        "thumb": thumbnail(image),
    }


def extract(records: list[ImageRecord]) -> dict[str, np.ndarray]:
    """Stack features of all records; ``image_id`` and ``group_id`` (-1 for none) align
    the rows with the box table."""
    feats = []
    for r in records:
        with Image.open(r.image_path) as image:
            feats.append(image_features(image))
    arrays = {key: np.stack([f[key] for f in feats]) for key in feats[0]}
    arrays["image_id"] = np.array([r.image_id for r in records])
    arrays["group_id"] = np.array(
        [-1 if r.group_id is None else r.group_id for r in records]
    )
    return arrays


def hamming(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamming distance between bit vectors along the last axis."""
    return np.count_nonzero(a != b, axis=-1)


def main(argv: list[str] | None = None) -> int:
    names = (argv if argv is not None else sys.argv[1:]) or [n for n in LOADERS if n not in GATED]
    for name in names:
        records = load_dataset(name)
        arrays = extract(records)
        out = tables.FEATURES_DIR / f"image_{name}.npz"
        tables.write_arrays(
            out,
            arrays,
            params={
                "dataset": name,
                "hash_size": HASH_SIZE,
                "hist_bins": HIST_BINS,
                "thumb": THUMB,
            },
            inputs=[r.image_path for r in records],
        )
        print(f"{name}: {len(records)} images -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
