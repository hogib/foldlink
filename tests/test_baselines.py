import numpy as np

from foldlink.baselines import QUANTILES, hdbscan_labels, hdbscan_run, oof_with
from foldlink.cluster import run


def toy(n_seq=10, size=4, folds=5, seed=0, noise=0.02):
    """Sequences of `size` images; similarity high within a sequence, low across."""
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(n_seq), size)
    S = np.where(groups[:, None] == groups[None], 0.9, 0.2) + rng.normal(0, noise, (len(groups),) * 2)
    S = (S + S.T) / 2
    np.fill_diagonal(S, 1.0)
    fold_of_seq = np.arange(n_seq) % folds
    i, j = np.triu_indices(len(groups), 1)
    keep = fold_of_seq[groups[i]] == fold_of_seq[groups[j]]
    i, j = i[keep], j[keep]
    oof = {"i": i, "j": j, "fold": fold_of_seq[groups[i]],
           "label": (groups[i] == groups[j]).astype(np.int8), "p": np.zeros(len(i))}  # fmt: skip
    return S, oof, groups


def test_quantile_grid_spans_and_increases():
    assert QUANTILES[0] == 0 and QUANTILES[-1] == 0.999
    assert np.all(np.diff(QUANTILES) > 0)


def test_oof_with_takes_scores_from_matrix():
    S, oof, _ = toy()
    o = oof_with(S, oof)
    assert np.array_equal(o["p"], S[oof["i"], oof["j"]])
    assert o["i"] is oof["i"] and o["label"] is oof["label"]


def test_similarity_baseline_recovers_clean_sequences():
    # noise-free: with noise the ARI objective's lowest tied threshold can sit on one
    # fold's between-sequence similarity, which merges two toy sequences
    S, oof, groups = toy(noise=0.0)
    within = S[oof["i"], oof["j"]]
    res = run(oof_with(S, oof), groups, thresholds=np.quantile(within, QUANTILES))
    assert res["average_ari"]["pooled"]["ari"] == 1.0
    assert res["average_recall95"]["pooled"]["pair_recall"] >= 0.95


def test_hdbscan_recovers_clean_sequences_and_labels_every_image():
    S, oof, groups = toy()
    res = hdbscan_run(S, oof, groups, sizes=(2, 3, 4))["hdbscan_ari"]
    assert (res["scene"] >= 0).all()
    assert res["pooled"]["ari"] == 1.0
    assert all(f["min_cluster_size"] in (2, 3, 4) for f in res["folds"])


def test_hdbscan_leaves_input_intact_and_is_order_free():
    S, oof, groups = toy(noise=0.15, seed=1)
    S0 = S.copy()
    first = hdbscan_labels(S, 2)
    hdbscan_labels(S, 5)
    assert np.array_equal(S, S0)
    assert np.array_equal(hdbscan_labels(S, 2), first)  # same result after other fits
