import csv

import numpy as np
import pytest

from foldlink import infer
from foldlink.data import ImageRecord
from foldlink.pairs import image_feature_matrices, image_pair_features
from foldlink.segment import dice_iou, group_bootstrap, resize_prob, split_folds

rng = np.random.default_rng(0)


def image_arrays(n):
    hist = rng.uniform(size=(n, 3, 16))
    hist /= hist.sum(axis=2, keepdims=True)
    return {
        "dhash": rng.integers(0, 2, (n, 64)).astype(bool),
        "phash": rng.integers(0, 2, (n, 64)).astype(bool),
        "hist": hist.reshape(n, -1).astype(np.float32),
        "thumb": rng.uniform(size=(n, 32, 32)).astype(np.float32),
    }


# -- frozen inference -------------------------------------------------------------


def test_cross_matrices_match_within_dataset_features():
    a = image_arrays(6)
    within = image_feature_matrices(a)
    i, j = np.triu_indices(6, k=1)
    for name, values in image_pair_features(a, i, j).items():
        assert np.allclose(within[name][i, j], values)
    # Splitting one set into two gives the same cross entries.
    first = {k: v[:2] for k, v in a.items()}
    rest = {k: v[2:] for k, v in a.items()}
    cross = image_feature_matrices(first, rest)
    for name in within:
        assert np.allclose(cross[name], within[name][:2, 2:])


def test_probability_matrix_and_duplicates():
    class FakeBooster:  # P = 1 - thumb correlation distance, deterministic
        def predict(self, X):
            return (X[:, 0] + 1) / 2

    a, b = image_arrays(3), image_arrays(4)
    b["thumb"][2] = a["thumb"][1] * 3 + 1  # exact affine copy: correlation 1
    P = infer.probability_matrix(FakeBooster(), ["thumb_corr"], a, b)
    assert P.shape == (3, 4)
    max_p, best = infer.cross_duplicates(P)
    assert best[1] == 2 and max_p[1] == pytest.approx(1.0)


def test_probability_matrix_rejects_box_features():
    with pytest.raises(ValueError, match="not image features"):
        infer.probability_matrix(None, ["box_iou"], image_arrays(2))


def test_within_scenes_symmetrises():
    P = np.array([[1, 0.9, 0.0], [0.7, 1, 0.1], [0.0, 0.1, 1]])
    labels = infer.within_scenes(P, "average", 0.5)
    assert labels[0] == labels[1] != labels[2]


def test_held_out_requires_freeze_tag(monkeypatch):
    monkeypatch.setattr(infer, "freeze_tags", lambda: [])
    with pytest.raises(PermissionError, match="held out"):
        infer.require_freeze("cvc-colonDB")
    infer.require_freeze("cvc-clinicDB")  # development data is always allowed
    monkeypatch.setattr(infer, "freeze_tags", lambda: ["freeze-1"])
    infer.require_freeze("cvc-colonDB")


# -- segmentation (no torch needed) -------------------------------------------------


def test_dice_iou():
    a = np.zeros((4, 4), bool)
    b = np.zeros((4, 4), bool)
    assert dice_iou(a, b) == (1.0, 1.0)  # both empty
    a[0, :2] = True
    assert dice_iou(a, b) == (0.0, 0.0)
    b[0, 1:3] = True  # 1 overlap, 2 + 2 pixels
    assert dice_iou(a, b) == (0.5, pytest.approx(1 / 3))


def records(groups):
    return [ImageRecord("d", str(k), None, None, g) for k, g in enumerate(groups)]


@pytest.mark.parametrize("split", ["sequence", "scene"])
def test_grouped_splits_keep_groups_together(split, tmp_path):
    groups = np.repeat(np.arange(10), 4)
    recs = records(groups)
    scenes = tmp_path / "scenes.csv"
    with open(scenes, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image_id", "scene_average_recall95"])
        w.writeheader()
        for r in recs:  # scenes merge sequence pairs: 0-1, 2-3, ...
            w.writerow({"image_id": r.image_id, "scene_average_recall95": r.group_id // 2})
    folds = split_folds(recs, split, n_folds=5, scenes_csv=scenes)
    key = groups if split == "sequence" else groups // 2
    seen = np.zeros(len(recs), int)
    for trn, val in folds:
        assert not set(key[trn]) & set(key[val])
        seen[val] += 1
    assert (seen == 1).all()


def test_random_split_is_a_partition():
    folds = split_folds(records([1] * 23), "random", n_folds=5)
    val = np.concatenate([v for _, v in folds])
    assert sorted(val.tolist()) == list(range(23))


def test_unknown_split():
    with pytest.raises(ValueError):
        split_folds(records([1, 2]), "patient")


def test_group_bootstrap_is_paired_and_centred():
    groups = np.repeat(np.arange(30), 3)
    a = rng.uniform(size=90)
    boot = group_bootstrap({"a": a, "same": a.copy(), "diff": a - a}, groups, replicates=300)
    assert np.array_equal(boot["a"], boot["same"])
    assert (boot["diff"] == 0).all()
    assert abs(boot["a"].mean() - a.mean()) < 0.02


def test_resize_prob():
    p = np.full((288, 384), 0.7, np.float32)
    assert resize_prob(p, (288, 384)) is p
    out = resize_prob(p, (500, 574))
    assert out.shape == (500, 574) and np.allclose(out, 0.7)


@pytest.mark.parametrize("split", ["histogram", "hdbscan"])
def test_baseline_scene_splits_keep_scenes_together(split, tmp_path, monkeypatch):
    from foldlink import segment

    groups = np.repeat(np.arange(10), 4)
    recs = records(groups)
    path, column = segment.GROUPED[split]
    scenes = tmp_path / "scenes.csv"
    with open(scenes, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image_id", column])
        w.writeheader()
        for r in recs:  # scenes merge sequence triples
            w.writerow({"image_id": r.image_id, column: r.group_id // 3})
    monkeypatch.setitem(segment.GROUPED, split, (scenes, column))
    folds = split_folds(recs, split, n_folds=3)
    for trn, val in folds:
        assert not set(groups[trn] // 3) & set(groups[val] // 3)


@pytest.mark.parametrize("arch", ["unet_r34", "deeplabv3p_r50"])
def test_architectures_build_and_keep_resolution(arch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("segmentation_models_pytorch")
    from foldlink.segment import ARCHS, RECIPE, SIZE, build_model

    cls, encoder = ARCHS[arch]
    model = build_model(RECIPE | {"arch": cls, "encoder": encoder, "encoder_weights": None}).eval()
    with torch.no_grad():
        out = model(torch.zeros(1, 3, *SIZE))
    assert out.shape == (1, 1, *SIZE)


def test_robust_compare_averages_seeds(tmp_path, monkeypatch):
    import json

    from foldlink import segment

    monkeypatch.setattr(segment, "SEG_DIR", tmp_path)
    monkeypatch.setattr(segment, "ROBUST_DIR", tmp_path / "robust")
    ids, seqs = [str(k) for k in range(12)], np.repeat(np.arange(4), 3)
    dice = {"sequence": 0.7, "random": 0.9, "scene": 0.72, "histogram": 0.75, "hdbscan": 0.85}
    for seed, shift in [(0, 0.0), (1, 0.02)]:
        for split, d in dice.items():
            out = tmp_path / "robust" / f"unet_r34_s{seed}" / f"cv_{split}"
            out.mkdir(parents=True)
            with open(out / "per_image.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["image_id", "sequence_id", "fold", "dice", "iou"])
                w.writeheader()
                for i, s in zip(ids, seqs):
                    w.writerow({"image_id": i, "sequence_id": s, "fold": 0,
                                "dice": d + shift, "iou": d})  # fmt: skip
    assert segment.cmd_robust_compare() == 0
    summary = json.loads((tmp_path / "robust" / "compare" / "summary.json").read_text())
    u = summary["unet_r34"]
    assert u["seeds"] == [0, 1] and "deeplabv3p_r50" not in summary
    assert u["dice_sequence"]["estimate"] == pytest.approx(0.71)
    assert u["dice_random_minus_sequence"]["estimate"] == pytest.approx(0.2)
    assert u["dice_random_minus_sequence"]["ci95"] == pytest.approx([0.2, 0.2])
    assert u["per_seed_dice"]["scene"] == pytest.approx({"0": 0.72, "1": 0.74})
