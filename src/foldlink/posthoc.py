"""Post hoc analyses on CVC-ClinicDB (after freeze 2; see "Post hoc analyses" in PROTOCOL.md).

The registered scenes of WP5 are clustered inside each outer fold, and those folds are the
folds of the sequence split, so the sequence ids already decide which images can be merged.
Someone without ids has to cluster the whole dataset at once. The analyses here do that
and are reported as post hoc, next to the registered results, never in their place.

``pairs``
    Leave-two-folds-out probabilities for the pairs that straddle two outer folds, which
    ``model.cross_validate`` drops: for each pair of folds (a, b), a classifier trained on
    the within-fold pairs of the other three folds (the kind of pairs the registered
    models are trained on) scores the pairs between a and b, so no probability comes
    from a model that saw either image. Rounds are chosen by the same
    nested CV. Within-fold pairs keep their registered out-of-fold probability.

``scenes``
    Whole-dataset scenes for foldlink (the full matrix above), the histogram similarity
    and HDBSCAN on DINOv2:

    - ``<source>_frozen``: the settings frozen on ClinicDB folds (foldlink 0.15, the
      baselines' recall-floor deploy thresholds, HDBSCAN's deploy ``min_cluster_size``)
    - ``<source>_r<NN>``: average linkage cut at the strictest height that keeps NN % of
      the same-sequence pairs together over the whole dataset (the recall sweep)
    - ``<source>_ari``: the cut with the best ARI
    - ``hdbscan_attached``: ``hdbscan_frozen`` with each noise frame moved to the scene
      of its most similar clustered frame

    The ``_r<NN>`` and ``_ari`` cuts are chosen with all sequence ids (in sample); how a
    cut chosen with few ids holds up is what ``budget`` measures.

``budget``
    Label budget: the cut is chosen as the strictest one keeping 95 % of the
    same-sequence pairs of k labelled sequences together, and scored on the other
    sequences, over random draws of the k sequences.

``cv``
    The WP8 cross-validation (recipe, scoring and code of ``foldlink.segment``) with
    folds formed from a ``scenes`` column, from ``random`` or from ``sequence``.
    ``--partition P`` replaces the single registered fold assignment by one drawn with
    seed P (groups in shuffled order, each to the currently smallest fold).

``compare``
    Optimism of every post hoc split against the registered sequence split (bootstrap
    over sequences), the recall sweep, and the repeated partitions with intervals that
    resample partitions as well as sequences. An interval inside +-``MARGIN`` Dice is
    reported as equivalent to the sequence split.

    uv run python -m foldlink.posthoc pairs
    uv run python -m foldlink.posthoc scenes
    uv run python -m foldlink.posthoc budget
    uv run --extra seg python -m foldlink.posthoc cv --groups histogram_r95 --seed 0
    uv run python -m foldlink.posthoc compare
"""

import argparse
import csv
import json
import re
import shutil
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.model_selection import GroupKFold, KFold

from foldlink import provenance, tables
from foldlink import segment as seg
from foldlink.baselines import OOF, embed_path, hdbscan_deploy_size, hdbscan_labels, similarity
from foldlink.cluster import SCENES_DIR, cluster, evaluate, prob_matrix
from foldlink.data import load_dataset
from foldlink.infer import FROZEN
from foldlink.model import (
    FOLDS,
    INNER_FOLDS,
    MODELS_DIR,
    PARAMS,
    ROUNDS,
    select_features,
    select_rounds,
    sequence_folds,
    train,
)

DATASET = "cvc-clinicDB"
FEATURES = "image"  # the frozen configuration
L2FO_DIR = MODELS_DIR / f"posthoc_l2fo_{DATASET}_{FEATURES}"
WHOLE_DIR = SCENES_DIR / f"posthoc_whole_{DATASET}"
BUDGET_DIR = Path("data/reports") / f"posthoc_budget_{DATASET}"
CV_DIR = "posthoc"  # under segment.SEG_DIR
RECALLS = (0.50, 0.65, 0.80, 0.90, 0.95, 0.99)
FLOOR = 0.95
BUDGET_K = (2, 3, 5, 10)
BUDGET_DRAWS = 500
MARGIN = 0.03  # Dice; equivalence margin fixed in PROTOCOL.md before the runs


# ------------------------------------------------------------------ pair probabilities


def l2fo(
    pairs: dict[str, np.ndarray],
    features: str = FEATURES,
    n_folds: int = FOLDS,
    max_rounds: int = ROUNDS,
    inner_folds: int = INNER_FOLDS,
    params: dict | None = None,
) -> tuple[dict[str, np.ndarray], list[dict], dict[int, int]]:
    """Probabilities of the pairs between two outer folds, each from a model trained on
    the pairs within the other folds. Returns the pairs, a record per fold pair and the
    sequence-to-fold map (that of ``model.cross_validate``)."""
    labelled = pairs["label"] >= 0
    names = pairs["feature_names"].tolist()
    X = pairs["X"][labelled][:, select_features(names, features)]
    y = pairs["label"][labelled].astype(np.int8)
    ga, gb = pairs["group_a"][labelled], pairs["group_b"][labelled]
    image_groups = np.full(len(pairs["image_id"]), -1, dtype=np.int64)
    image_groups[pairs["i"][labelled]] = ga
    image_groups[pairs["j"][labelled]] = gb
    folds = sequence_folds(image_groups[image_groups >= 0], n_folds)
    fa = np.array([folds[int(g)] for g in ga])
    fb = np.array([folds[int(g)] for g in gb])
    p = np.full(len(y), np.nan)
    report = []
    for a, b in combinations(range(n_folds), 2):
        val = (fa != fb) & np.isin(fa, (a, b)) & np.isin(fb, (a, b))
        # as in ``cross_validate``: the within-fold pairs of the training folds
        trn = (fa == fb) & ~np.isin(fa, (a, b))
        tag = f"folds {a}+{b}"
        rounds, _ = select_rounds(X[trn], y[trn], ga[trn], gb[trn], image_groups, tag,
                                  inner_folds, max_rounds, params)  # fmt: skip
        model = train(X[trn], y[trn], tag, X[val], y[val], rounds, params)
        p[val] = model.predict(X[val])
        report.append({
            "folds": [a, b], "rounds": rounds, "train_pairs": int(trn.sum()),
            "pairs": int(val.sum()), "positives": int(y[val].sum()),
            "mean_p": float(p[val].mean()),
            "share_at_frozen_threshold": float((p[val] >= FROZEN["threshold"]).mean()),
        })  # fmt: skip
        print(f"[{tag}] {report[-1]['pairs']} pairs, mean p {report[-1]['mean_p']:.4f}, "
              f"{report[-1]['share_at_frozen_threshold']:.4%} at or above "
              f"{FROZEN['threshold']}", flush=True)  # fmt: skip
    cross = fa != fb
    idx = np.flatnonzero(labelled)[cross]
    out = {
        "i": pairs["i"][idx], "j": pairs["j"][idx], "label": y[cross],
        "fold_a": fa[cross].astype(np.int8), "fold_b": fb[cross].astype(np.int8),
        "p": p[cross].astype(np.float32),
    }  # fmt: skip
    return out, report, folds


def full_matrix(n: int, oof: dict[str, np.ndarray], cross: dict[str, np.ndarray]) -> np.ndarray:
    """All-pairs probability matrix: registered out-of-fold pairs plus ``l2fo`` pairs."""
    return prob_matrix(n, np.concatenate([oof["i"], cross["i"]]),
                       np.concatenate([oof["j"], cross["j"]]),
                       np.concatenate([oof["p"], cross["p"]]).astype(np.float64))  # fmt: skip


def _new_dir(target: Path) -> Path:
    if target.exists():
        raise FileExistsError(f"{target} exists; move it away to rerun")
    tmp = target.with_name(f".{target.name}.partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    return tmp


def cmd_pairs() -> int:
    pairs_path = tables.FEATURES_DIR / f"pairs_{DATASET}.npz"
    pairs, oof = tables.read_arrays(pairs_path), tables.read_arrays(OOF)
    tmp = _new_dir(L2FO_DIR)
    t0 = time.monotonic()
    cross, report, folds = l2fo(pairs)
    # the fold map must be the one behind the registered out-of-fold pairs
    labelled = pairs["label"] >= 0
    seq_of = dict(zip(pairs["i"][labelled].tolist(), pairs["group_a"][labelled].tolist()))
    seq_of |= dict(zip(pairs["j"][labelled].tolist(), pairs["group_b"][labelled].tolist()))
    if any(folds[seq_of[int(i)]] != f for i, f in zip(oof["i"], oof["fold"])):
        raise RuntimeError("fold map differs from that of the out-of-fold pairs")
    if np.isnan(cross["p"]).any() or not len(cross["p"]):
        raise RuntimeError("cross-fold pairs are incomplete")
    full_matrix(len(pairs["image_id"]), oof, cross)  # raises if any pair is missing
    with open(tmp / "cross.npz", "wb") as f:
        np.savez_compressed(f, **cross)
    metrics = {"features": FEATURES, "fold_pairs": report, "pairs": int(len(cross["p"])),
               "positives": int(cross["label"].sum()),
               "seconds": round(time.monotonic() - t0, 1)}  # fmt: skip
    (tmp / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    provenance.write(tmp / "provenance.json", {"command": "pairs", "features": FEATURES,
                     "params": PARAMS}, inputs=[pairs_path, OOF])  # fmt: skip
    tmp.rename(L2FO_DIR)
    print(f"done: {metrics['pairs']} cross-fold pairs -> {L2FO_DIR}", flush=True)
    return 0


# ------------------------------------------------------------------------- clustering


def linkage_cuts(S: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Every distinct partition of average linkage on ``1 - S``, strictest first.

    Returns the thresholds on S (decreasing) and ``labels[c]``, the scene of each image
    at cut c. The first cut leaves every image alone, the last joins them all. Each cut
    lies halfway between two merge heights, so that ``cluster(S, "average", t)`` gives
    the same scenes at its threshold t whatever the rounding."""
    n = len(S)
    Z = linkage(squareform(1 - S, checks=False), method="average")
    heights = np.unique(Z[:, 2])
    step = np.diff(heights, append=heights[-1] + 2e-6) / 2
    labels = [np.arange(n)]
    for h in heights + step:
        labels.append(np.unique(fcluster(Z, t=h, criterion="distance"), return_inverse=True)[1])
    return np.concatenate([[np.inf], 1 - (heights + step)]), np.stack(labels)


def _together(labels: np.ndarray, minlength: int = 0) -> np.ndarray:
    """Pairs placed together, per label."""
    counts = np.bincount(labels, minlength=minlength)
    return counts * (counts - 1) // 2


def sequence_pairs(labels: np.ndarray, seq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``both[c, s]``: same-sequence pairs of sequence s that cut c keeps together, and
    ``true[s]``: all its pairs. ``seq`` holds sequence indices 0..S-1."""
    n_seq, n = seq.max() + 1, labels.shape[1]
    both = np.empty((len(labels), n_seq), dtype=np.int64)
    for c, lab in enumerate(labels):
        joint, inverse = np.unique(seq * n + lab, return_inverse=True)  # (sequence, scene)
        both[c] = np.bincount(joint // n, weights=_together(inverse, len(joint)),
                              minlength=n_seq)  # fmt: skip
    return both, _together(seq, n_seq)


def strictest(both: np.ndarray, true: np.ndarray, target: float, select=slice(None)) -> int:
    """First (strictest) cut whose pair recall over the selected sequences reaches
    ``target``. Recall never falls along the cuts, and the last cut reaches 1."""
    total = true[select].sum()
    if total == 0:
        raise ValueError("the selected sequences have no pairs")
    recall = both[:, select].sum(axis=1) / total
    return int(np.argmax(recall >= target - 1e-12))


def attach_noise(S: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Move every single-image scene to the scene of its most similar clustered image."""
    clustered = np.bincount(labels)[labels] > 1
    if clustered.all() or not clustered.any():
        return labels
    out = labels.copy()
    nearest = np.argmax(S[np.ix_(~clustered, clustered)], axis=1)
    out[~clustered] = labels[clustered][nearest]
    return np.unique(out, return_inverse=True)[1]


def assign_folds(groups: np.ndarray, n_folds: int = FOLDS, partition: int | None = None) -> np.ndarray:
    """Fold of each image, groups kept whole. Without ``partition``: ``GroupKFold``, as
    registered. With it: the groups in an order shuffled with that seed, each assigned
    to the fold that is smallest at that point."""
    fold = np.empty(len(groups), dtype=int)
    if partition is None:
        for k, (_, val) in enumerate(GroupKFold(n_folds).split(groups, groups=groups)):
            fold[val] = k
        return fold
    uniq, inv, counts = np.unique(groups, return_inverse=True, return_counts=True)
    if len(uniq) < n_folds:
        raise ValueError(f"{len(uniq)} groups cannot fill {n_folds} folds")
    sizes, of_group = np.zeros(n_folds, dtype=int), np.empty(len(uniq), dtype=int)
    for g in np.random.default_rng(partition).permutation(len(uniq)):
        of_group[g] = int(np.argmin(sizes))
        sizes[of_group[g]] += counts[g]
    return of_group[inv]


def fold_report(seq: np.ndarray, fold: np.ndarray) -> dict:
    """What a fold assignment does to the sequences: sizes and the leakage it leaves."""
    n_folds = fold.max() + 1
    test = np.bincount(fold, minlength=n_folds)
    table = np.zeros((seq.max() + 1, n_folds), dtype=np.int64)  # images per sequence, fold
    np.add.at(table, (seq, fold), 1)
    per_seq = table.sum(axis=1)
    pairs = (per_seq * (per_seq - 1) // 2).sum()
    kept = (table * (table - 1) // 2).sum()
    return {
        "test_images": test.tolist(),
        "train_images": (len(fold) - test).tolist(),
        "sequences_split": int(((table > 0).sum(axis=1) > 1).sum()),
        "same_sequence_pairs_split": float(1 - kept / pairs) if pairs else 0.0,
        # test images with at least one image of their sequence in their training set
        "test_images_with_sequence_in_training": int((per_seq[seq] > table[seq, fold]).sum()),
    }


def describe(seq: np.ndarray, labels: np.ndarray, setting: dict) -> dict:
    sizes = np.sort(np.bincount(labels))[::-1]
    # too few scenes for the folds: such a column cannot be used as a split
    folds = fold_report(seq, assign_folds(labels)) if len(sizes) >= FOLDS else None
    return setting | evaluate(seq, labels) | {
        "largest_scenes": sizes[:5].tolist(),
        "single_image_scenes": int((sizes == 1).sum()),
        "folds": folds,
    }  # fmt: skip


def sources(n: int) -> tuple[dict[str, np.ndarray], list[Path]]:
    """Similarity matrices clustered by average linkage: foldlink and the histogram."""
    cross_path = L2FO_DIR / "cross.npz"
    if not cross_path.is_file():
        raise FileNotFoundError(f"{cross_path} missing; run `posthoc pairs` first")
    P = full_matrix(n, tables.read_arrays(OOF), tables.read_arrays(cross_path))
    inputs = [OOF, cross_path, tables.FEATURES_DIR / f"image_{DATASET}.npz"]
    return {"foldlink": P, "histogram": similarity("histogram")}, inputs


def frozen_threshold(source: str) -> float:
    if source == "foldlink":
        return float(FROZEN["threshold"])
    metrics = SCENES_DIR / f"baseline_{source}_{DATASET}" / "metrics.json"
    return float(json.loads(metrics.read_text())["average_recall95"]["deploy_threshold"])


def whole_scenes(
    S: dict[str, np.ndarray], seq: np.ndarray, frozen: dict[str, float],
    dino: np.ndarray | None = None, min_cluster_size: int | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, dict]]:
    """Scene labels per column and what produced them (see the module docstring)."""
    labels, info = {}, {}

    def add(name, lab, setting):
        labels[name], info[name] = lab, describe(seq, lab, setting)

    for source, M in S.items():
        t = frozen[source]
        add(f"{source}_frozen", cluster(M, "average", t), {"source": source, "threshold": t})
        thresholds, cuts = linkage_cuts(M)
        both, true = sequence_pairs(cuts, seq)
        for target in RECALLS:
            c = strictest(both, true, target)
            add(f"{source}_r{round(target * 100)}", cuts[c],
                {"source": source, "threshold": float(thresholds[c]), "target_recall": target,
                 "chosen": "in sample, all sequence ids"})  # fmt: skip
        ari = [evaluate(seq, lab)["ari"] for lab in cuts]
        c = int(np.argmax(ari))
        add(f"{source}_ari", cuts[c], {"source": source, "threshold": float(thresholds[c]),
                                       "chosen": "in sample, best ARI"})  # fmt: skip
    if dino is not None:
        lab = hdbscan_labels(dino, min_cluster_size)
        setting = {"source": "dinov2", "min_cluster_size": int(min_cluster_size)}
        add("hdbscan_frozen", lab, setting)
        add("hdbscan_attached", attach_noise(dino, lab), setting | {"noise": "nearest scene"})
    return labels, info


def _sequences(records) -> np.ndarray:
    return np.unique([r.group_id for r in records], return_inverse=True)[1]


def cmd_scenes() -> int:
    records = load_dataset(DATASET)
    seq = _sequences(records)
    S, inputs = sources(len(records))
    frozen = {source: frozen_threshold(source) for source in S}
    dino = similarity("dinov2")
    size = hdbscan_deploy_size(dino, tables.read_arrays(OOF),
                               np.array([r.group_id for r in records]))  # fmt: skip
    tmp = _new_dir(WHOLE_DIR)
    labels, info = whole_scenes(S, seq, frozen, dino, size)
    rows = [{"image_id": r.image_id, "sequence_id": r.group_id}
            | {name: int(lab[k]) for name, lab in labels.items()}
            for k, r in enumerate(records)]  # fmt: skip
    inputs += [embed_path(DATASET)]
    inputs += [SCENES_DIR / f"baseline_{s}_{DATASET}" / "metrics.json" for s in S if s != "foldlink"]
    params = {"command": "scenes", "recalls": list(RECALLS), "frozen": frozen,
              "min_cluster_size": size}  # fmt: skip
    tables.write(tmp / "scenes.csv", rows, params=params, inputs=inputs)
    (tmp / "metrics.json").write_text(json.dumps(info, indent=2) + "\n")
    provenance.write(tmp / "provenance.json", params, inputs=inputs)
    tmp.rename(WHOLE_DIR)
    for name, m in info.items():
        f = m["folds"]
        folds = (f"train {min(f['train_images'])}-{max(f['train_images'])} sequences split "
                 f"{f['sequences_split']}" if f else f"fewer than {FOLDS} scenes: no split")  # fmt: skip
        print(f"{name:18s} scenes {m['scenes']:3d} prec {m['pair_precision']:.3f} "
              f"rec {m['pair_recall']:.3f} largest {m['largest_scenes'][0]:3d} {folds}",
              flush=True)  # fmt: skip
    return 0


# ----------------------------------------------------------------------- label budget


def budget(
    S: np.ndarray, seq: np.ndarray, ks=BUDGET_K, draws: int = BUDGET_DRAWS, seed: int = 0,
    floor: float = FLOOR,
) -> dict:
    """For each k: the cut chosen on k labelled sequences (strictest with their pair
    recall >= ``floor``), scored on the images of the other sequences."""
    thresholds, cuts = linkage_cuts(S)
    both, true = sequence_pairs(cuts, seq)
    n_seq = len(true)
    usable = np.flatnonzero(true > 0)  # a one-image sequence says nothing about recall
    rng = np.random.default_rng(seed)
    out = {}
    for k in ks:
        if k >= n_seq or k > len(usable):
            continue
        rec, prec, thr, scenes = [], [], [], []
        for _ in range(draws):
            known = rng.choice(usable, size=k, replace=False)
            c = strictest(both, true, floor, known)
            rest = ~np.isin(seq, known)
            m = evaluate(seq[rest], cuts[c][rest])
            rec.append(m["pair_recall"])
            prec.append(m["pair_precision"])
            thr.append(thresholds[c])
            scenes.append(len(np.unique(cuts[c])))
        rec, prec = np.array(rec), np.array(prec)

        def spread(v):
            return {"median": float(np.median(v)),
                    "p05": float(np.percentile(v, 5)), "p95": float(np.percentile(v, 95))}

        out[str(k)] = {
            "draws": draws,
            "held_out_recall": spread(rec),
            "held_out_precision": spread(prec),
            "threshold": spread(np.array(thr)),
            "scenes": spread(np.array(scenes)),
            "share_recall_at_floor": float((rec >= floor).mean()),
            "share_recall_at_0.90": float((rec >= 0.90).mean()),
        }
    return out


def cmd_budget() -> int:
    records = load_dataset(DATASET)
    seq = _sequences(records)
    S, inputs = sources(len(records))
    S["dinov2"] = similarity("dinov2")
    inputs.append(embed_path(DATASET))
    tmp = _new_dir(BUDGET_DIR)
    summary = {name: budget(M, seq) for name, M in S.items()}
    if not any(summary.values()):
        print("no budget could be evaluated", file=sys.stderr)
        return 1
    (tmp / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    provenance.write(tmp / "provenance.json", {"command": "budget", "k": list(BUDGET_K),
                     "draws": BUDGET_DRAWS, "floor": FLOOR, "seed": 0}, inputs=inputs)  # fmt: skip
    tmp.rename(BUDGET_DIR)
    for name, per_k in summary.items():
        for k, m in per_k.items():
            r = m["held_out_recall"]
            print(f"{name:10s} k={k:>2s} held-out recall {r['median']:.3f} "
                  f"[{r['p05']:.3f}, {r['p95']:.3f}] at floor in "
                  f"{m['share_recall_at_floor']:.0%} of draws", flush=True)  # fmt: skip
    return 0


# ------------------------------------------------------------------- cross-validation


def image_folds(records, groups: str, partition: int | None = None, n_folds: int = FOLDS,
                scenes_csv: Path | None = None) -> np.ndarray:
    """Fold of each image for ``random``, ``sequence`` or a column of the post hoc
    scenes. Without ``partition`` the assignment is the registered one."""
    if groups == "random":
        fold = np.empty(len(records), dtype=int)
        state = seg.RECIPE["seed"] if partition is None else partition
        for k, (_, val) in enumerate(KFold(n_folds, shuffle=True, random_state=state)
                                     .split(np.arange(len(records)))):  # fmt: skip
            fold[val] = k
        return fold
    if groups == "sequence":
        labels = np.array([r.group_id for r in records])
    else:
        with open(scenes_csv or WHOLE_DIR / "scenes.csv", newline="") as f:
            rows = {row["image_id"]: row for row in csv.DictReader(f)}
        if groups not in next(iter(rows.values())):
            raise ValueError(f"unknown scene column {groups!r}")
        labels = np.array([int(rows[r.image_id][groups]) for r in records])
    return assign_folds(labels, n_folds, partition)


def run_name(groups: str, partition: int | None) -> str:
    return f"cv_{groups}" + ("" if partition is None else f"_p{partition}")


def cmd_cv(groups: str, arch: str, seed: int, partition: int | None, smoke: bool) -> int:
    cls, encoder = seg.ARCHS[arch]
    recipe = seg.RECIPE | {"arch": cls, "encoder": encoder, "seed": seed}
    recipe |= {"epochs": 1} if smoke else {}
    records = load_dataset(DATASET)
    fold = image_folds(records, groups, partition)
    seq = _sequences(records)
    images, masks = seg.load_images(records), seg.load_masks(records)
    native = seg.load_masks(records, size=None)
    name = ("smoke_" if smoke else "") + run_name(groups, partition)
    target, tmp = seg._target(f"{CV_DIR}/{arch}_s{seed}/{name}")
    rows, per_fold = [], []
    for k in range(1 if smoke else fold.max() + 1):
        trn, val = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        model = seg.train_model(images, masks, trn, recipe, f"{name} fold {k}",
                                max_steps=20 if smoke else None)  # fmt: skip
        prob = seg.predict(model, images, val)
        scores = [seg.dice_iou(seg.resize_prob(p, native[i].shape) >= recipe["threshold"],
                               native[i]) for p, i in zip(prob, val)]  # fmt: skip
        for i, (d, j) in zip(val, scores):
            rows.append({"image_id": records[i].image_id, "sequence_id": records[i].group_id,
                         "fold": k, "dice": d, "iou": j})  # fmt: skip
        per_fold.append({"fold": k, "images": len(val), "train_images": len(trn),
                         "dice": float(np.mean([s[0] for s in scores])),
                         "iou": float(np.mean([s[1] for s in scores]))})  # fmt: skip
        print(f"[{name} fold {k}] Dice {per_fold[-1]['dice']:.4f} "
              f"IoU {per_fold[-1]['iou']:.4f}", flush=True)  # fmt: skip
    metrics = {"groups": groups, "partition": partition, "smoke": smoke, "recipe": recipe,
               "folds": per_fold, "leakage": fold_report(seq, fold),
               "dice": float(np.mean([r["dice"] for r in rows])),
               "iou": float(np.mean([r["iou"] for r in rows]))}  # fmt: skip
    seg._write_rows(tmp / "per_image.csv", rows)
    (tmp / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    scenes = [] if groups in ("random", "sequence") else [WHOLE_DIR / "scenes.csv"]
    provenance.write(tmp / "provenance.json", {"command": "cv", "groups": groups, "arch": arch,
                     "partition": partition, "smoke": smoke, "recipe": recipe},
                     inputs=scenes)  # fmt: skip
    tmp.rename(target)
    print(f"done: {name} Dice {metrics['dice']:.4f} IoU {metrics['iou']:.4f} -> {target}",
          flush=True)  # fmt: skip
    return 0


# ---------------------------------------------------------------------------- compare


def partition_bootstrap(
    scores: np.ndarray, reference: np.ndarray, seq: np.ndarray,
    replicates: int = seg.BOOTSTRAP, seed: int = 0,
) -> np.ndarray:
    """Bootstrap of mean(scores) - mean(reference), both ``[partition, image]``.

    Each replicate resamples the sequences and, independently for the two splits, their
    partitions, so the interval carries the choice of fold assignment as well as that
    of the recordings."""
    rng = np.random.default_rng(seed)
    n_seq = seq.max() + 1
    out = np.empty(replicates)
    for r in range(replicates):
        w = np.bincount(rng.integers(0, n_seq, n_seq), minlength=n_seq)[seq]
        a = scores[rng.integers(0, len(scores), len(scores))].mean(axis=0)
        b = reference[rng.integers(0, len(reference), len(reference))].mean(axis=0)
        out[r] = (w * (a - b)).sum() / w.sum()
    return out


def _equivalent(ci: list[float], margin: float = MARGIN) -> bool:
    return -margin < ci[0] and ci[1] < margin


def _per_image(path: Path, ids: list[str]) -> np.ndarray:
    rows = seg._read_per_image(path)
    return np.array([float(rows[i]["dice"]) for i in ids])


def compare(base: Path, registered: Path, scene_info: dict, margin: float = MARGIN):
    """Summary per architecture from the finished runs under ``base``. The reference of
    the single runs is the sequence split with the registered fold assignment: its rerun
    under ``base`` (same machine as the post hoc runs) where that exists for a seed, else
    the run of the registered grid (``registered``). Where both exist, their difference
    is reported as ``sequence_rerun_minus_registered``."""
    summary, inputs = {}, []
    for arch in seg.ARCHS:
        single: dict[str, dict[int, Path]] = {}
        parts: dict[str, dict[int, dict[int, Path]]] = {}
        for path in sorted(base.glob(f"{arch}_s*/cv_*/per_image.csv")):
            seed = int(path.parent.parent.name.rsplit("_s", 1)[1])
            m = re.fullmatch(r"cv_(.+?)(?:_p(\d+))?", path.parent.name)
            if m.group(2) is None:
                single.setdefault(m.group(1), {})[seed] = path
            else:
                parts.setdefault(m.group(1), {}).setdefault(int(m.group(2)), {})[seed] = path
        old = {int(p.parent.parent.name.rsplit("_s", 1)[1]): p
               for p in sorted(registered.glob(f"{arch}_s*/cv_sequence/per_image.csv"))}  # fmt: skip
        rerun = single.pop("sequence", {})
        ref = old | rerun
        if not ref or not (single or parts):
            continue
        first = seg._read_per_image(next(iter(ref.values())))
        ids = sorted(first, key=int)
        seq = np.unique([int(first[i]["sequence_id"]) for i in ids], return_inverse=True)[1]
        entry: dict = {"splits": {}, "partitions": {},
                       "reference": {str(s): "rerun" if s in rerun else "registered"
                                     for s in sorted(ref)}}  # fmt: skip
        both = sorted(set(old) & set(rerun))
        if both:
            inputs += [old[s] for s in both] + [rerun[s] for s in both]
            d = (np.mean([_per_image(rerun[s], ids) for s in both], axis=0)
                 - np.mean([_per_image(old[s], ids) for s in both], axis=0))  # fmt: skip
            entry["sequence_rerun_minus_registered"] = {
                "estimate": float(d.mean()), "seeds": both,
                "ci95": seg.interval(seg.group_bootstrap({"d": d}, seq)["d"]),
            }
        for groups, runs in sorted(single.items()):
            seeds = sorted(set(runs) & set(ref))
            if not seeds:
                continue
            used = [runs[s] for s in seeds] + [ref[s] for s in seeds]
            inputs += used
            d = (np.mean([_per_image(runs[s], ids) for s in seeds], axis=0)
                 - np.mean([_per_image(ref[s], ids) for s in seeds], axis=0))  # fmt: skip
            ci = seg.interval(seg.group_bootstrap({"d": d}, seq)["d"])
            info = scene_info.get(groups, {})
            entry["splits"][groups] = {
                "optimism": float(d.mean()), "ci95": ci, "seeds": seeds,
                "equivalent_to_sequence": _equivalent(ci, margin),
            } | {k: info[k] for k in ("pair_recall", "pair_precision", "scenes") if k in info}
        if "sequence" in parts:
            def stack(groups):
                by_partition = parts[groups]
                seeds = sorted(set.intersection(*(set(v) for v in by_partition.values())))
                if not seeds:
                    return None, []
                used = [v[s] for v in by_partition.values() for s in seeds]
                return np.stack([np.mean([_per_image(v[s], ids) for s in seeds], axis=0)
                                 for _, v in sorted(by_partition.items())]), used  # fmt: skip

            reference, used = stack("sequence")
            if reference is None:
                continue
            for groups in sorted(set(parts) - {"sequence"}):
                scores, more = stack(groups)
                if scores is None:
                    continue
                inputs += used + more
                ci = seg.interval(partition_bootstrap(scores, reference, seq))
                per = scores.mean(axis=1)
                entry["partitions"][groups] = {
                    "optimism": float(scores.mean() - reference.mean()), "ci95": ci,
                    "partitions": sorted(parts[groups]),
                    "dice_per_partition": per.tolist(),
                    "dice_sd_over_partitions": float(per.std(ddof=1)) if len(per) > 1 else None,
                    "equivalent_to_sequence": _equivalent(ci, margin),
                }
            per = reference.mean(axis=1)
            entry["partitions"]["sequence"] = {
                "partitions": sorted(parts["sequence"]), "dice_per_partition": per.tolist(),
                "dice_sd_over_partitions": float(per.std(ddof=1)) if len(per) > 1 else None,
            }
        if entry["splits"] or entry["partitions"]:
            summary[arch] = entry
    return summary, sorted(set(inputs))


def cmd_compare() -> int:
    metrics = WHOLE_DIR / "metrics.json"
    info = json.loads(metrics.read_text()) if metrics.is_file() else {}
    summary, inputs = compare(seg.SEG_DIR / CV_DIR, seg.ROBUST_DIR, info)
    if not summary:
        print("nothing to compare", file=sys.stderr)
        return 1
    target, tmp = seg._target(f"{CV_DIR}/compare")
    (tmp / "summary.json").write_text(json.dumps({"margin": MARGIN} | summary, indent=2) + "\n")
    provenance.write(tmp / "provenance.json", {"command": "compare", "margin": MARGIN},
                     inputs=inputs + ([metrics] if info else []))  # fmt: skip
    tmp.rename(target)
    for arch, entry in summary.items():
        print(f"== {arch} (reference per seed: {entry['reference']})", flush=True)
        if "sequence_rerun_minus_registered" in entry:
            v = entry["sequence_rerun_minus_registered"]
            print(f"  sequence rerun minus registered {v['estimate']:+.4f} "
                  f"[{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]", flush=True)
        for kind in ("splits", "partitions"):
            for groups, v in entry[kind].items():
                if "optimism" not in v:
                    continue
                recall = f" recall {v['pair_recall']:.3f}" if "pair_recall" in v else ""
                print(f"  {kind[:-1]:9s} {groups:18s} {v['optimism']:+.4f} "
                      f"[{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]{recall}"
                      f"{' equivalent' if v['equivalent_to_sequence'] else ''}", flush=True)  # fmt: skip
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Post hoc whole-dataset analyses (ClinicDB).")
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("pairs", "scenes", "budget", "compare"):
        sub.add_parser(name)
    cv = sub.add_parser("cv")
    cv.add_argument("--groups", required=True,
                    help="random, sequence or a column of the post hoc scenes.csv")
    cv.add_argument("--arch", choices=list(seg.ARCHS), default="unet_r34")
    cv.add_argument("--seed", type=int, required=True)
    cv.add_argument("--partition", type=int, help="draw the fold assignment with this seed")
    cv.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)
    if args.command == "cv":
        return cmd_cv(args.groups, args.arch, args.seed, args.partition, args.smoke)
    return {"pairs": cmd_pairs, "scenes": cmd_scenes, "budget": cmd_budget,
            "compare": cmd_compare}[args.command]()  # fmt: skip


if __name__ == "__main__":
    sys.exit(main())
