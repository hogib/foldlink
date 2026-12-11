import csv

import numpy as np
import pytest

from foldlink import posthoc
from foldlink.cluster import cluster, evaluate
from foldlink.posthoc import (
    assign_folds,
    attach_noise,
    budget,
    compare,
    fold_report,
    full_matrix,
    image_folds,
    l2fo,
    linkage_cuts,
    partition_bootstrap,
    sequence_pairs,
    strictest,
    whole_scenes,
)
from test_cluster import block_P
from test_model import synthetic_pairs


def noisy_blocks(sizes, seed=0):
    """Block similarity with noise, so that average linkage has many distinct cuts."""
    rng = np.random.default_rng(seed)
    P, labels = block_P(sizes, inside=0.8, outside=0.2)
    noise = rng.uniform(-0.15, 0.15, P.shape)
    P = np.clip(P + (noise + noise.T) / 2, 0, 1)
    np.fill_diagonal(P, 1.0)
    return P, labels


def test_cuts_run_from_singletons_to_one_scene_and_match_cluster():
    S, _ = noisy_blocks([4, 5, 3])
    thresholds, cuts = linkage_cuts(S)
    assert len(np.unique(cuts[0])) == len(S) and len(np.unique(cuts[-1])) == 1
    assert (np.diff(thresholds) < 0).all()
    for t, lab in zip(thresholds[1:], cuts[1:]):
        assert evaluate(lab, cluster(S, "average", t))["ari"] == 1.0


def test_sequence_pairs_agree_with_evaluate():
    S, seq = noisy_blocks([4, 5, 3, 1])
    _, cuts = linkage_cuts(S)
    both, true = sequence_pairs(cuts, seq)
    assert true.tolist() == [6, 10, 3, 0]
    for c, lab in enumerate(cuts):
        assert both[c].sum() / true.sum() == pytest.approx(evaluate(seq, lab)["pair_recall"])


def test_strictest_cut_reaches_the_target_and_the_one_before_does_not():
    S, seq = noisy_blocks([6, 6, 6], seed=1)
    _, cuts = linkage_cuts(S)
    both, true = sequence_pairs(cuts, seq)
    recall = both.sum(axis=1) / true.sum()
    assert (np.diff(recall) >= 0).all()
    c = strictest(both, true, 0.9)
    assert recall[c] >= 0.9 > recall[c - 1]
    known = np.array([0])  # only sequence 0 is labelled
    c0 = strictest(both, true, 1.0, known)
    assert both[c0, 0] == true[0] and both[c0 - 1, 0] < true[0]


def test_attach_noise_moves_single_images_to_their_nearest_scene():
    S, _ = block_P([3, 3])
    labels = np.array([0, 0, 2, 1, 1, 3])  # images 2 and 5 are noise
    assert attach_noise(S, labels).tolist() == [0, 0, 0, 1, 1, 1]
    alone = np.arange(4)
    assert attach_noise(np.eye(4), alone) is alone  # nothing to attach to


def test_partitions_keep_groups_whole_and_differ():
    groups = np.repeat(np.arange(12), [5, 1, 9, 3, 3, 7, 2, 8, 4, 6, 1, 2])
    registered = assign_folds(groups, 4)
    drawn = [assign_folds(groups, 4, partition=p) for p in range(4)]
    for fold in [registered, *drawn]:
        assert set(fold) == {0, 1, 2, 3}
        assert all(len(set(fold[groups == g])) == 1 for g in np.unique(groups))
    assert (assign_folds(groups, 4, partition=2) == drawn[2]).all()
    assert any((a != b).any() for a, b in zip(drawn, drawn[1:]))
    with pytest.raises(ValueError):
        assign_folds(np.array([0, 0, 1]), 4, partition=0)


def test_fold_report_counts_the_leakage_a_split_leaves():
    seq = np.array([0, 0, 0, 1, 1, 2])
    whole = fold_report(seq, np.array([0, 0, 0, 1, 1, 1]))
    assert whole["sequences_split"] == 0 and whole["same_sequence_pairs_split"] == 0
    assert whole["test_images_with_sequence_in_training"] == 0
    assert whole["train_images"] == [3, 3]
    split = fold_report(seq, np.array([0, 0, 1, 1, 1, 0]))  # sequence 0 is split 2 + 1
    assert split["sequences_split"] == 1
    assert split["same_sequence_pairs_split"] == pytest.approx(2 / 4)
    assert split["test_images_with_sequence_in_training"] == 3


def test_l2fo_scores_every_cross_fold_pair_with_an_unseen_model():
    pairs = synthetic_pairs()
    cross, report, folds = l2fo(pairs, features="all", n_folds=5, max_rounds=10,
                                inner_folds=3, params={"min_data_in_leaf": 5})  # fmt: skip
    seq = np.repeat(np.arange(10), 6)
    fold = np.array([folds[s] for s in seq])
    n_cross = int((fold[pairs["i"]] != fold[pairs["j"]]).sum())
    assert len(cross["p"]) == n_cross == sum(r["pairs"] for r in report)
    assert len(report) == 10 and not np.isnan(cross["p"]).any()
    assert cross["label"].sum() == 0  # a sequence never spans two folds
    assert (fold[cross["i"]] == cross["fold_a"]).all()
    # with the within-fold pairs the matrix is complete
    within = fold[pairs["i"]] == fold[pairs["j"]]
    oof = {"i": pairs["i"][within], "j": pairs["j"][within], "p": np.full(within.sum(), 0.5)}
    P = full_matrix(len(seq), oof, cross)
    assert P.shape == (60, 60) and (P == P.T).all()
    with pytest.raises(ValueError, match="incomplete"):
        full_matrix(len(seq), {k: v[1:] for k, v in oof.items()}, cross)


def test_whole_scenes_columns():
    S, seq = noisy_blocks([8, 8, 8, 8, 8], seed=2)
    labels, info = whole_scenes({"histogram": S}, seq, {"histogram": 0.5}, dino=S,
                                min_cluster_size=3)  # fmt: skip
    assert info["histogram_frozen"]["ari"] == 1.0
    assert info["histogram_ari"]["ari"] == 1.0
    for target in posthoc.RECALLS:
        m = info[f"histogram_r{round(target * 100)}"]
        assert m["pair_recall"] >= target
    assert info["histogram_r50"]["scenes"] >= info["histogram_r99"]["scenes"]
    assert info["hdbscan_attached"]["single_image_scenes"] == 0
    assert set(labels) == set(info) and len(labels["histogram_r95"]) == len(seq)
    assert sum(info["histogram_frozen"]["folds"]["test_images"]) == len(seq)
    merged, _ = whole_scenes({"histogram": S}, seq, {"histogram": 0.0})
    assert len(np.unique(merged["histogram_frozen"])) == 1  # too few scenes to split
    assert whole_scenes({"histogram": S}, seq, {"histogram": 0.0})[1]["histogram_frozen"]["folds"] is None


def test_budget_scores_only_the_unlabelled_sequences():
    S, seq = noisy_blocks([6] * 8, seed=3)
    out = budget(S, seq, ks=(2, 4, 8), draws=20)
    assert set(out) == {"2", "4"}  # k = 8 would leave nothing to score
    for m in out.values():
        r = m["held_out_recall"]
        assert 0 <= r["p05"] <= r["median"] <= r["p95"] <= 1
        assert 0 <= m["share_recall_at_floor"] <= m["share_recall_at_0.90"] <= 1


def test_partition_bootstrap_sees_partition_variance():
    rng = np.random.default_rng(0)
    seq = np.repeat(np.arange(10), 5)
    image = rng.normal(0.8, 0.05, 50)
    same = np.stack([image] * 4)
    assert np.ptp(partition_bootstrap(same, same, seq, replicates=200)) == pytest.approx(0)
    shifted = same + np.array([-0.1, 0.0, 0.0, 0.1])[:, None]  # partitions disagree
    boot = partition_bootstrap(shifted, same, seq, replicates=200)
    assert boot.std() > 0.01 and abs(boot.mean()) < 0.02


def _run(path, ids, seq, dice):
    path.mkdir(parents=True)
    with open(path / "per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image_id", "sequence_id", "fold", "dice", "iou"])
        w.writeheader()
        for i, s, d in zip(ids, seq, dice):
            w.writerow({"image_id": i, "sequence_id": s, "fold": 0, "dice": d, "iou": d})


def test_compare_reads_single_runs_and_partitions(tmp_path):
    rng = np.random.default_rng(1)
    ids, seq = [str(k) for k in range(1, 41)], np.repeat(np.arange(8), 5)
    truth = rng.uniform(0.6, 0.9, 40)
    base, registered = tmp_path / "posthoc", tmp_path / "robust"
    for seed in (0, 1):
        _run(registered / f"unet_r34_s{seed}" / "cv_sequence", ids, seq, truth)
        _run(base / f"unet_r34_s{seed}" / "cv_histogram_r95", ids, seq, truth + 0.01)
        _run(base / f"unet_r34_s{seed}" / "cv_leaky", ids, seq, truth + 0.10)
    for p in range(3):
        _run(base / "unet_r34_s0" / f"cv_sequence_p{p}", ids, seq, truth)
        _run(base / "unet_r34_s0" / f"cv_random_p{p}", ids, seq, truth + 0.1 + 0.01 * p)
    summary, inputs = compare(base, registered, {"histogram_r95": {"pair_recall": 0.95}})
    splits = summary["unet_r34"]["splits"]
    assert splits["histogram_r95"]["optimism"] == pytest.approx(0.01)
    assert splits["histogram_r95"]["equivalent_to_sequence"]
    assert splits["histogram_r95"]["pair_recall"] == 0.95 and splits["histogram_r95"]["seeds"] == [0, 1]
    assert not splits["leaky"]["equivalent_to_sequence"]
    parts = summary["unet_r34"]["partitions"]
    assert parts["random"]["optimism"] == pytest.approx(0.11)
    assert parts["random"]["partitions"] == [0, 1, 2]
    assert parts["random"]["ci95"][0] < 0.11 < parts["random"]["ci95"][1]
    assert parts["sequence"]["dice_sd_over_partitions"] == pytest.approx(0)
    assert "deeplabv3p_r50" not in summary and len(inputs) == 12
    assert summary["unet_r34"]["reference"] == {"0": "registered", "1": "registered"}
    # a rerun of the sequence split on the machine of the post hoc runs becomes the reference
    _run(base / "unet_r34_s0" / "cv_sequence", ids, seq, truth + 0.02)
    summary, _ = compare(base, registered, {})
    entry = summary["unet_r34"]
    assert entry["reference"] == {"0": "rerun", "1": "registered"} and "sequence" not in entry["splits"]
    assert entry["splits"]["histogram_r95"]["optimism"] == pytest.approx(0.0)  # 0.01 - 0.02 / 2
    assert entry["sequence_rerun_minus_registered"]["estimate"] == pytest.approx(0.02)
    assert entry["sequence_rerun_minus_registered"]["seeds"] == [0]


def test_image_folds(tmp_path):
    from foldlink.data import ImageRecord

    records = [ImageRecord("d", str(k), tmp_path, tmp_path, k // 4) for k in range(40)]
    scenes = tmp_path / "scenes.csv"
    with open(scenes, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image_id", "sequence_id", "pairs_of_sequences"])
        w.writeheader()
        for r in records:
            w.writerow({"image_id": r.image_id, "sequence_id": r.group_id,
                        "pairs_of_sequences": r.group_id // 2})  # fmt: skip
    seq = np.array([r.group_id for r in records])
    for groups, whole in (("sequence", seq), ("pairs_of_sequences", seq // 2)):
        for partition in (None, 3):
            fold = image_folds(records, groups, partition, scenes_csv=scenes)
            assert all(len(set(fold[whole == g])) == 1 for g in np.unique(whole))
            assert np.bincount(fold).tolist() == [8] * 5
    assert (image_folds(records, "random") != image_folds(records, "random", 1)).any()
    assert fold_report(seq, image_folds(records, "random"))["sequences_split"] > 0
    with pytest.raises(ValueError, match="unknown scene column"):
        image_folds(records, "nope", scenes_csv=scenes)
