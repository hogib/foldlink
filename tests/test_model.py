import numpy as np
import pytest

from foldlink.model import (
    IMAGE_FEATURES,
    cross_validate,
    pair_folds,
    select_features,
    sequence_folds,
)

NAMES = ["d_w", "box_iou", "hist_l1", "thumb_corr"]


def synthetic_pairs(n_seq=10, per_seq=6, seed=0):
    """Images in sequences; one informative feature (hist_l1 small within a sequence)."""
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(n_seq), per_seq)
    i, j = np.triu_indices(len(groups), k=1)
    label = (groups[i] == groups[j]).astype(np.int8)
    X = rng.uniform(size=(len(i), len(NAMES))).astype(np.float32)
    X[:, 2] = np.where(label == 1, 0.1, 0.6) + rng.normal(0, 0.1, len(i))
    return {
        "i": i, "j": j, "image_id": np.arange(len(groups)).astype(str),
        "group_a": groups[i], "group_b": groups[j], "label": label,
        "X": X, "feature_names": np.array(NAMES),
    }  # fmt: skip


def test_select_features():
    assert select_features(NAMES, "all") == [0, 1, 2, 3]
    assert select_features(NAMES, "image") == [2, 3]
    assert select_features(NAMES, "box") == [0, 1]
    assert {"hist_l1", "thumb_corr"} <= IMAGE_FEATURES
    with pytest.raises(ValueError):
        select_features(NAMES, "mask")


def test_every_sequence_in_exactly_one_fold():
    groups = np.repeat(np.arange(12), [5, 1, 9, 3, 3, 7, 2, 8, 4, 6, 1, 2])
    folds = sequence_folds(groups, 4)
    assert sorted(folds) == list(range(12))
    assert set(folds.values()) == {0, 1, 2, 3}


def test_straddling_pairs_dropped():
    folds = {1: 0, 2: 0, 3: 1}
    f = pair_folds(np.array([1, 1, 2, 3]), np.array([1, 2, 3, 3]), folds)
    assert f.tolist() == [0, 0, -1, 1]


def test_cross_validation_keeps_validation_images_unseen():
    pairs = synthetic_pairs()
    res = cross_validate(pairs, n_folds=5, max_rounds=20, inner_folds=3, params={"min_data_in_leaf": 5})
    oof = res["oof"]
    # Validation images of a fold never appear in another fold's validation pairs.
    for k in range(5):
        imgs_k = set(oof["i"][oof["fold"] == k]) | set(oof["j"][oof["fold"] == k])
        others = set(oof["i"][oof["fold"] != k]) | set(oof["j"][oof["fold"] != k])
        assert not imgs_k & others
    m = res["metrics"]
    assert m["pooled"]["pairs"] + m["dropped_straddling_pairs"] == len(pairs["label"])
    assert m["pooled"]["pr_auc"] > 0.95
    assert m["baseline_best_single_feature"]["feature"] == "hist_l1"
    assert not np.isnan(oof["p"]).any()


def test_feature_group_restricts_columns():
    res = cross_validate(synthetic_pairs(), features="box", n_folds=5, max_rounds=5, inner_folds=3,
                         params={"min_data_in_leaf": 5})  # fmt: skip
    assert res["names"] == ["d_w", "box_iou"]
    assert res["X"].shape[1] == 2
    assert res["metrics"]["pooled"]["pr_auc"] < 0.6  # box columns carry no signal here


def test_select_rounds_uses_only_given_sequences(monkeypatch):
    import foldlink.model as fm

    pairs = synthetic_pairs()
    groups = np.repeat(np.arange(10), 6)
    train_seqs = (pairs["group_a"] < 7) & (pairs["group_b"] < 7)
    seen = []
    real_train = fm.train

    def spy(X, y, tag, X_val=None, y_val=None, *args, **kwargs):
        seen.append(len(X) + (0 if X_val is None else len(X_val)))
        return real_train(X, y, tag, X_val, y_val, *args, **kwargs)

    monkeypatch.setattr(fm, "train", spy)
    rounds, curve = fm.select_rounds(
        pairs["X"][train_seqs], pairs["label"][train_seqs],
        pairs["group_a"][train_seqs], pairs["group_b"][train_seqs],
        groups, "t", n_folds=3, max_rounds=15, params={"min_data_in_leaf": 5},
    )  # fmt: skip
    assert 1 <= rounds <= 15 and len(curve) == 15
    assert len(seen) == 3 and max(seen) <= train_seqs.sum()


def test_noise_selects_few_rounds():
    pairs = synthetic_pairs()
    pairs["X"][:, 2] = np.random.default_rng(1).uniform(size=len(pairs["X"]))
    res = cross_validate(pairs, n_folds=5, max_rounds=60, inner_folds=3,
                         params={"min_data_in_leaf": 5})  # fmt: skip
    assert all(f["rounds"] < 30 for f in res["metrics"]["folds"])
