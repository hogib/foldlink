import math

import numpy as np
import pytest

from foldlink import tables
from foldlink.images import hamming
from foldlink.pairs import (
    PAIR_ROWS,
    bhattacharyya_matrix,
    build,
    correlation_matrix,
    hamming_matrix,
    pair_labels,
    report,
)

rng = np.random.default_rng(0)


def box_row(image_id, x0, y0, x1, y1, **extra):
    row = {"dataset": "d", "image_id": image_id, "group_id": math.nan,
           "n_boxes": 1.0, "mask_frac": 0.1, "fill": 1.0, "aspect": 1.0,
           "x0": x0, "y0": y0, "x1": x1, "y1": y1,
           "w": x1 - x0, "h": y1 - y0, "box_area": (x1 - x0) * (y1 - y0),
           "cx": (x0 + x1) / 2, "cy": (y0 + y1) / 2, "center_dist": 0.0}  # fmt: skip
    return row | extra


def image_arrays(n, groups):
    hist = rng.uniform(size=(n, 3, 16))
    hist /= hist.sum(axis=2, keepdims=True)
    return {
        "image_id": np.array([str(k) for k in range(n)]),
        "group_id": np.array(groups),
        "dhash": rng.integers(0, 2, (n, 64)).astype(bool),
        "phash": rng.integers(0, 2, (n, 64)).astype(bool),
        "hist": hist.reshape(n, -1).astype(np.float32),
        "thumb": rng.uniform(size=(n, 32, 32)).astype(np.float32),
    }


def test_matrices_match_direct_computation():
    bits = rng.integers(0, 2, (5, 64)).astype(bool)
    assert np.array_equal(hamming_matrix(bits), hamming(bits[:, None], bits[None]))

    x = rng.normal(size=(5, 8, 8))
    flat = x.reshape(5, -1)
    assert np.allclose(correlation_matrix(x), np.corrcoef(flat))

    hist = rng.uniform(size=(4, 3, 16))
    hist /= hist.sum(axis=2, keepdims=True)
    coef = bhattacharyya_matrix(hist.reshape(4, -1))
    direct = np.mean([np.sqrt(hist[0, c] * hist[1, c]).sum() for c in range(3)])
    assert coef[0, 1] == pytest.approx(direct)
    assert np.allclose(np.diag(coef), 1)


def test_flat_thumbnail_has_zero_correlation():
    x = np.stack([np.ones((4, 4)), rng.normal(size=(4, 4))])
    assert correlation_matrix(x)[0, 1] == 0


def test_labels():
    groups = np.array([1, 1, 2, -1])
    i, j = np.triu_indices(4, k=1)
    assert pair_labels(groups, i, j).tolist() == [1, 0, -1, 0, -1, -1]


def test_build_box_features():
    rows = [
        box_row("0", 0.0, 0.0, 0.4, 0.4),
        box_row("1", 0.2, 0.2, 0.6, 0.6),  # overlaps box 0: 0.04 / 0.28
        box_row("2", 0.0, 0.0, 0.4, 0.4),  # identical to box 0
    ]
    pairs = build(rows, image_arrays(3, [1, 1, 2]))
    names = pairs["feature_names"].tolist()
    X = pairs["X"]
    assert len(X) == 3 and X.shape[1] == len(names)
    assert [(a, b) for a, b in zip(pairs["i"], pairs["j"])] == [(0, 1), (0, 2), (1, 2)]
    iou = X[:, names.index("box_iou")]
    assert iou.tolist() == pytest.approx([0.04 / 0.28, 1.0, 0.04 / 0.28])
    shift = X[:, names.index("centroid_shift")]
    assert shift[1] == 0 and shift[0] == pytest.approx(math.hypot(0.2, 0.2))
    assert X[1, names.index("logratio_box_area")] == 0
    assert pairs["label"].tolist() == [1, 0, 0]
    assert pairs["group_a"].tolist() == [1, 1, 1]
    assert pairs["group_b"].tolist() == [1, 2, 2]


def test_build_image_features():
    arrays = image_arrays(3, [-1, -1, -1])
    arrays["dhash"][2] = arrays["dhash"][0]
    arrays["thumb"][2] = arrays["thumb"][0] * 2 + 1  # affine copy: correlation 1
    pairs = build([box_row(str(k), 0, 0, 0.5, 0.5) for k in range(3)], arrays)
    names = pairs["feature_names"].tolist()
    assert pairs["X"][1, names.index("dhash_hamming")] == 0
    assert pairs["X"][1, names.index("thumb_corr")] == pytest.approx(1, abs=1e-6)
    assert (pairs["label"] == -1).all()
    assert report(pairs) == {"pairs": 3, "labelled": 0}


def test_build_rejects_misaligned_tables():
    arrays = image_arrays(2, [1, 1])
    rows = [box_row("1", 0, 0, 0.5, 0.5), box_row("0", 0, 0, 0.5, 0.5)]
    with pytest.raises(ValueError, match="aligned"):
        build(rows, arrays)


def test_empty_mask_gives_nan_box_features_only():
    nan_box = {k: math.nan for k in ("x0", "y0", "x1", "y1", "w", "h", "box_area",
                                     "aspect", "fill", "cx", "cy", "center_dist")}  # fmt: skip
    rows = [box_row("0", 0, 0, 0.5, 0.5), box_row("1", 0, 0, 0.5, 0.5) | nan_box]
    pairs = build(rows, image_arrays(2, [1, 2]))
    names = pairs["feature_names"].tolist()
    assert math.isnan(pairs["X"][0, names.index("box_iou")])
    assert not math.isnan(pairs["X"][0, names.index("hist_l1")])


def test_report_orients_auc():
    arrays = image_arrays(6, [1, 1, 1, 2, 2, 2])
    rows = [box_row(str(k), 0, 0, 0.5, 0.5) for k in range(6)]
    pairs = build(rows, arrays)
    names = pairs["feature_names"].tolist()
    same = pairs["label"] == 1
    pairs["X"][:, names.index("thumb_corr")] = np.where(same, 0.9, 0.1)  # similarity
    pairs["X"][:, names.index("hist_l1")] = np.where(same, 0.1, 0.9)  # distance
    rep = report(pairs)
    assert rep["positives"] == 6
    assert rep["auc"]["thumb_corr"] == 1.0
    assert rep["auc"]["hist_l1"] == 1.0


def test_pair_file_roundtrip(tmp_path):
    pairs = build([box_row(str(k), 0, 0, 0.5, 0.5) for k in range(4)],
                  image_arrays(4, [1, 1, 2, 2]))  # fmt: skip
    path = tmp_path / "p.npz"
    tables.write_arrays(path, pairs, params={}, rows=PAIR_ROWS)
    back = tables.read_arrays(path)
    assert np.array_equal(back["X"], pairs["X"])
    assert back["feature_names"].tolist() == pairs["feature_names"].tolist()


features = tables.FEATURES_DIR
real = pytest.mark.skipif(
    not (features / "box_cvc-clinicDB.csv").is_file(), reason="feature tables not built"
)


@real
def test_real_clinicdb_pairs():
    pairs = build(
        tables.read(features / "box_cvc-clinicDB.csv"),
        tables.read_arrays(features / "image_cvc-clinicDB.npz"),
    )
    assert len(pairs["label"]) == 612 * 611 // 2
    assert (pairs["label"] >= 0).all()
    assert not np.isnan(pairs["X"]).any()  # every ClinicDB image has a box
