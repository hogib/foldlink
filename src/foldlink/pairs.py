"""WP3: pair features and same-scene labels.

Every unordered pair of images in a dataset (i < j) is described by a fixed vector of
dissimilarities between the two images' box and image features. Image distances are
computed as n x n matrices and indexed, which keeps memory at O(n^2) scalars instead
of O(pairs x feature size).

Labels: 1 when both images carry the same ``group_id`` (ClinicDB ``sequence_id``),
0 when both carry different ones, -1 when either is unknown (ColonDB).

    uv run python -m foldlink.pairs [dataset ...]  # writes data/features/pairs_<name>.npz
"""

import json
import sys

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.metrics import roc_auc_score

from foldlink import tables
from foldlink.data import LOADERS

# Per-image box features compared by absolute difference.
BOX_DIFF = ("w", "h", "box_area", "aspect", "fill", "cx", "cy", "center_dist",
            "mask_frac", "n_boxes")  # fmt: skip
# Scale features also compared by |log ratio|, which is insensitive to lesion size.
BOX_LOG_RATIO = ("box_area", "aspect")

# Arrays in a pair file with one entry per pair (``image_id`` is per image,
# ``feature_names`` per column of ``X``).
PAIR_ROWS = ("i", "j", "group_a", "group_b", "label", "X")

# Pair features where larger means *more* similar; all others are dissimilarities.
SIMILARITIES = frozenset({"box_iou", "thumb_corr", "hist_bhattacharyya"})


def _column(rows: list[dict], key: str) -> np.ndarray:
    return np.array([r[key] for r in rows], dtype=np.float64)


def box_pair_features(
    rows: list[dict], i: np.ndarray, j: np.ndarray
) -> dict[str, np.ndarray]:
    feats = {}
    for k in BOX_DIFF:
        v = _column(rows, k)
        feats[f"d_{k}"] = np.abs(v[i] - v[j])
    for k in BOX_LOG_RATIO:
        v = _column(rows, k)
        feats[f"logratio_{k}"] = np.abs(np.log(v[i] / v[j]))

    x0, y0, x1, y1 = (_column(rows, k) for k in ("x0", "y0", "x1", "y1"))
    inter_w = np.clip(np.minimum(x1[i], x1[j]) - np.maximum(x0[i], x0[j]), 0, None)
    inter_h = np.clip(np.minimum(y1[i], y1[j]) - np.maximum(y0[i], y0[j]), 0, None)
    inter = inter_w * inter_h
    area = (x1 - x0) * (y1 - y0)
    feats["box_iou"] = inter / (area[i] + area[j] - inter)

    cx, cy = _column(rows, "cx"), _column(rows, "cy")
    feats["centroid_shift"] = np.hypot(cx[i] - cx[j], cy[i] - cy[j])
    return feats


# The matrix functions compare every row of ``a`` with every row of ``b`` (default:
# ``a`` itself), so the same code serves pairs within one dataset and across two.


def hamming_matrix(bits: np.ndarray, other: np.ndarray | None = None) -> np.ndarray:
    a = bits.astype(np.float32)
    b = a if other is None else other.astype(np.float32)
    return a @ (1 - b).T + (1 - a) @ b.T


def _unit_rows(x: np.ndarray) -> np.ndarray:
    x = x.reshape(len(x), -1).astype(np.float64)
    x = x - x.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, norm, out=np.zeros_like(x), where=norm > 0)  # flat image -> 0


def correlation_matrix(x: np.ndarray, other: np.ndarray | None = None) -> np.ndarray:
    a = _unit_rows(x)
    b = a if other is None else _unit_rows(other)
    return a @ b.T


def bhattacharyya_matrix(
    hist: np.ndarray, other: np.ndarray | None = None, channels: int = 3
) -> np.ndarray:
    """Mean Bhattacharyya coefficient over channels (1 = identical histograms)."""
    ra = np.sqrt(hist.reshape(len(hist), channels, -1).astype(np.float64))
    rb = ra if other is None else np.sqrt(
        other.reshape(len(other), channels, -1).astype(np.float64)
    )
    return np.mean([ra[:, c] @ rb[:, c].T for c in range(channels)], axis=0)


def image_feature_matrices(
    a: dict[str, np.ndarray], b: dict[str, np.ndarray] | None = None
) -> dict[str, np.ndarray]:
    """Every image pair feature as an n_a x n_b matrix (``b`` defaults to ``a``)."""
    b = a if b is None else b
    ha, hb = a["hist"].astype(np.float64), b["hist"].astype(np.float64)
    return {
        "dhash_hamming": hamming_matrix(a["dhash"], b["dhash"]),
        "phash_hamming": hamming_matrix(a["phash"], b["phash"]),
        "hist_l1": cdist(ha, hb, "cityblock"),
        "hist_bhattacharyya": bhattacharyya_matrix(ha, hb),
        "thumb_corr": correlation_matrix(a["thumb"], b["thumb"]),
    }


def image_pair_features(
    arrays: dict[str, np.ndarray], i: np.ndarray, j: np.ndarray
) -> dict[str, np.ndarray]:
    return {name: m[i, j] for name, m in image_feature_matrices(arrays).items()}


def pair_labels(groups: np.ndarray, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    """1 same group, 0 different groups, -1 when either group is unknown (< 0)."""
    known = (groups[i] >= 0) & (groups[j] >= 0)
    return np.where(known, (groups[i] == groups[j]).astype(np.int8), -1).astype(np.int8)


def build(box_rows: list[dict], image_arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """All i < j pairs with features, labels and the groups of both images."""
    ids = [r["image_id"] for r in box_rows]
    if ids != image_arrays["image_id"].tolist():
        raise ValueError("box and image feature tables are not aligned by image_id")
    groups = image_arrays["group_id"].astype(np.int64)
    i, j = np.triu_indices(len(ids), k=1)
    feats = box_pair_features(box_rows, i, j) | image_pair_features(image_arrays, i, j)
    return {
        "i": i.astype(np.int32),
        "j": j.astype(np.int32),
        "image_id": np.array(ids),
        "group_a": groups[i],
        "group_b": groups[j],
        "label": pair_labels(groups, i, j),
        "X": np.column_stack(list(feats.values())).astype(np.float32),
        "feature_names": np.array(list(feats)),
    }


def report(pairs: dict[str, np.ndarray]) -> dict:
    """Class balance and single-feature ROC AUC (oriented so > 0.5 = informative)."""
    label = pairs["label"]
    out: dict = {"pairs": int(len(label)), "labelled": int((label >= 0).sum())}
    if out["labelled"] == 0:
        return out
    known = label >= 0
    y = label[known]
    out["positives"] = int(y.sum())
    out["positive_rate"] = float(y.mean())
    out["auc"] = {}
    for col, name in enumerate(pairs["feature_names"].tolist()):
        x = pairs["X"][known, col].astype(np.float64)
        ok = ~np.isnan(x)
        score = x[ok] if name in SIMILARITIES else -x[ok]
        out["auc"][name] = float(roc_auc_score(y[ok], score))
    return out


def main(argv: list[str] | None = None) -> int:
    names = (argv if argv is not None else sys.argv[1:]) or list(LOADERS)
    for name in names:
        box_path = tables.FEATURES_DIR / f"box_{name}.csv"
        image_path = tables.FEATURES_DIR / f"image_{name}.npz"
        pairs = build(tables.read(box_path), tables.read_arrays(image_path))
        out = tables.FEATURES_DIR / f"pairs_{name}.npz"
        tables.write_arrays(
            out,
            pairs,
            params={"dataset": name},
            inputs=[box_path, image_path],
            rows=PAIR_ROWS,
        )
        rep = report(pairs)
        out.with_name(f"pairs_{name}.report.json").write_text(json.dumps(rep, indent=2) + "\n")
        print(f"{name}: {rep['pairs']} pairs, {rep['labelled']} labelled -> {out}", flush=True)
        if "auc" in rep:
            print(f"  positives {rep['positives']} ({rep['positive_rate']:.1%})", flush=True)
            for feat, auc in sorted(rep["auc"].items(), key=lambda kv: -kv[1]):
                print(f"  {feat:22s} AUC {auc:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
