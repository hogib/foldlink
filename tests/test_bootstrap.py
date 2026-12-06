import numpy as np
import pytest

from foldlink.bootstrap import (
    BASELINE,
    bootstrap,
    pair_index,
    pair_weights,
    statistics,
    weighted_pair_scores,
)


def test_pair_index_matches_triu_order():
    n = 7
    i, j = np.triu_indices(n, k=1)
    assert np.array_equal(pair_index(i, j, n), np.arange(len(i)))


def test_pair_weights():
    counts = np.array([2, 0, 1])
    w = pair_weights(np.array([0, 0, 1, 2]), np.array([0, 2, 2, 2]), counts)
    # within-sequence pairs: m (copies are separate clusters); across: m_a * m_b
    assert w.tolist() == [2, 2, 0, 1]


def test_weighted_pair_scores():
    label = np.array([1, 1, 0, 0])
    together = np.array([True, False, True, False])
    assert weighted_pair_scores(label, together, np.ones(4)) == (0.5, 0.5)
    # Up-weighting the correctly merged pair raises both precision and recall.
    p, r = weighted_pair_scores(label, together, np.array([3.0, 1, 1, 1]))
    assert (p, r) == (0.75, 0.75)


def synthetic(rng, n_seq=12, per_seq=5):
    seq = np.repeat(np.arange(n_seq), per_seq)
    i, j = np.triu_indices(len(seq), k=1)
    label = (seq[i] == seq[j]).astype(np.int8)
    good = label + rng.normal(0, 0.5, len(i))
    return {
        "label": label, "seq_a": seq[i], "seq_b": seq[j],
        "scores": {"all": good + rng.normal(0, 0.05, len(i)), "image": good.copy(),
                   "box": rng.normal(size=len(i)), BASELINE: good.copy()},
        "together": {"image": label == 1, "all": (label == 1) | (rng.uniform(size=len(i)) < 0.05)},
    }, n_seq  # fmt: skip


def test_identical_models_have_zero_difference():
    data, n_seq = synthetic(np.random.default_rng(0))
    s = statistics(data, np.ones(len(data["label"])))
    assert s["pr_auc_image_minus_box"] > 0.3
    assert s[f"pr_auc_all_minus_{BASELINE}"] == pytest.approx(
        s["pr_auc_all"] - s[f"pr_auc_{BASELINE}"]
    )
    assert s["scene_recall_image"] == 1.0 and s["scene_precision_image"] == 1.0


def test_bootstrap_intervals():
    data, n_seq = synthetic(np.random.default_rng(1))
    data["scores"]["image"] = data["scores"]["all"].copy()  # image == all exactly
    summary = bootstrap(data, n_seq, replicates=50, seed=0)
    same = summary["pr_auc_all_minus_image"]
    assert same["estimate"] == 0 and same["ci95"] == [0.0, 0.0]
    better = summary["pr_auc_image_minus_box"]
    assert better["ci95"][0] > 0 and better["share_positive"] == 1.0
    lo, hi = summary["pr_auc_all"]["ci95"]
    assert lo <= summary["pr_auc_all"]["estimate"] <= hi
    assert summary["scene_precision_image_minus_all"]["share_positive"] == 1.0


def test_resampling_keeps_positive_rate_unbiased():
    rng = np.random.default_rng(0)
    n_seq, per_seq = 30, 6
    seq = np.repeat(np.arange(n_seq), per_seq)
    i, j = np.triu_indices(len(seq), k=1)
    a, b = seq[i], seq[j]
    positive = a == b
    rates = []
    for _ in range(400):
        counts = np.bincount(rng.integers(0, n_seq, n_seq), minlength=n_seq)
        w = pair_weights(a, b, counts)
        rates.append(w[positive].sum() / w.sum())
    assert np.mean(rates) == pytest.approx(positive.mean(), rel=0.05)
