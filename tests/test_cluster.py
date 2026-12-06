import numpy as np
import pytest

from foldlink.cluster import (
    cluster,
    evaluate,
    fold_matrices,
    objective_curve,
    prob_matrix,
    run,
    select_thresholds,
)


def block_P(sizes, inside=0.9, outside=0.05):
    labels = np.repeat(np.arange(len(sizes)), sizes)
    P = np.where(labels[:, None] == labels[None], inside, outside)
    np.fill_diagonal(P, 1.0)
    return P, labels


@pytest.mark.parametrize("method", ["cc", "average"])
def test_recovers_clean_blocks(method):
    P, labels = block_P([3, 4, 2])
    pred = cluster(P, method, 0.5)
    assert evaluate(labels, pred)["ari"] == 1.0


def test_average_linkage_resists_chaining():
    P, labels = block_P([4, 4])
    P[3, 4] = P[4, 3] = 0.85  # one false-positive bridge, below within-scene 0.9
    assert len(np.unique(cluster(P, "cc", 0.5))) == 1
    assert evaluate(labels, cluster(P, "average", 0.5))["ari"] == 1.0


def test_single_image():
    assert cluster(np.ones((1, 1)), "average", 0.5).tolist() == [0]


def test_unknown_method():
    with pytest.raises(ValueError):
        cluster(np.eye(2), "ward", 0.5)


def test_prob_matrix_requires_all_pairs():
    i, j = np.triu_indices(3, k=1)
    P = prob_matrix(3, i, j, np.array([0.1, 0.2, 0.3]))
    assert P[2, 1] == 0.3 and P[1, 1] == 1
    with pytest.raises(ValueError, match="incomplete"):
        prob_matrix(3, i[:2], j[:2], np.array([0.1, 0.2]))


def test_pair_precision_and_recall():
    true = np.array([0, 0, 0, 1, 1])
    pred = np.array([0, 0, 1, 1, 1])  # splits sequence 0, merges image 2 into 1
    m = evaluate(true, pred)
    # true-together pairs: (0,1),(0,2),(1,2),(3,4) = 4; predicted together: (0,1),(2,3),(2,4),(3,4) = 4
    # both: (0,1),(3,4) = 2
    assert m["pair_precision"] == 0.5 and m["pair_recall"] == 0.5
    assert m["scenes"] == 2 and m["sequences"] == 2


def cell(ari=0.0, both=0, pred=0, true=0):
    return {"ari": ari, "pairs_both": both, "pairs_pred": pred, "pairs_true": true}


def test_threshold_selection_ignores_own_fold():
    thresholds = np.array([0.3, 0.5, 0.7])
    grid = [
        [cell(0.0), cell(0.0), cell(1.0)],  # fold 0 alone would pick 0.7
        [cell(0.9), cell(0.1), cell(0.1)],
        [cell(0.8), cell(0.2), cell(0.1)],
    ]
    assert select_thresholds(grid, "ari", thresholds) == [0.3, 0.7, 0.7]  # fold 0 gets 0.3


def test_recall95_picks_strictest_threshold_meeting_recall():
    thresholds = np.array([0.1, 0.3, 0.5, 0.7])
    # recall per threshold (pooled over folds): 1.0, 0.97, 0.9, 0.5
    fold = [cell(both=100, pred=200, true=100), cell(both=97, pred=120, true=100),
            cell(both=90, pred=95, true=100), cell(both=50, pred=50, true=100)]  # fmt: skip
    grid = [fold, fold, fold]
    assert select_thresholds(grid, "recall95", thresholds) == [0.3, 0.3, 0.3]
    curve = objective_curve(grid, [0, 1, 2], "recall95")
    assert np.isinf(curve[2]) and np.isinf(curve[3])


def test_recall95_unreachable_falls_back_to_lowest():
    grid = [[cell(both=1, pred=1, true=10)] * 2] * 2
    assert select_thresholds(grid, "recall95", np.array([0.2, 0.4])) == [0.2, 0.2]


def test_f2_prefers_recall():
    # threshold 0: precision 0.5, recall 1.0 (F2 0.833); threshold 1: precision 1.0,
    # recall 0.5 (F2 0.556). ARI-neutral; F2 must pick the high-recall threshold.
    fold = [cell(both=10, pred=20, true=10), cell(both=5, pred=5, true=10)]
    curve = objective_curve([fold, fold], [0, 1], "f2")
    assert curve[0] == pytest.approx(5 * 0.5 * 1.0 / (4 * 0.5 + 1.0))
    assert curve[0] > curve[1]


def test_unknown_objective():
    with pytest.raises(ValueError):
        objective_curve([[cell()]], [0], "accuracy")


def synthetic_oof(rng):
    """Two outer folds, each with two sequences; probabilities favour same sequence."""
    groups = np.array([0, 0, 0, 1, 1, 2, 2, 2, 3, 3])
    fold_of = {0: 0, 1: 0, 2: 1, 3: 1}
    i, j = np.triu_indices(len(groups), k=1)
    keep = np.array([fold_of[groups[a]] == fold_of[groups[b]] for a, b in zip(i, j)])
    i, j = i[keep], j[keep]
    same = groups[i] == groups[j]
    p = np.where(same, 0.8, 0.2) + rng.normal(0, 0.05, len(i))
    return {"i": i, "j": j, "p": p, "fold": np.array([fold_of[groups[a]] for a in i]),
            "label": same.astype(np.int8)}, groups  # fmt: skip


def test_fold_matrices_and_run():
    oof, groups = synthetic_oof(np.random.default_rng(0))
    folds = fold_matrices(oof, groups)
    assert [f["images"].tolist() for f in folds] == [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]
    res = run(oof, groups, thresholds=np.array([0.3, 0.5, 0.7]))
    assert len(res) == 6  # 2 methods x 3 objectives
    for key, r in res.items():
        assert r["pooled"]["ari"] == 1.0, key
        scene = r["scene"]
        assert (scene >= 0).all()
        assert not set(scene[:5]) & set(scene[5:])  # scene ids unique across folds
