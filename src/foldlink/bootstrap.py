"""Sequence-level bootstrap for the feature-group comparison (WP6).

Sequences, not pairs, are the independent units: pairs from one sequence share images
and are strongly correlated. Each replicate draws the dataset's sequences with
replacement; every out-of-fold pair is weighted by how often it occurs in the resampled
data (see ``pair_weights``), and pairs touching an undrawn sequence get weight 0. All
models are scored on the same replicate, so differences are paired.

Statistics per replicate:

- PR-AUC of each feature group's classifier and of the best single feature
  (``hist_bhattacharyya``, the WP3/WP4 baseline)
- pair precision and recall of the scenes from average linkage with the recall-floor
  threshold (``scene_average_recall95``)

Reported: the point estimate on the original data, a percentile 95 % interval, and for
differences the share of replicates in which the difference is positive.

The trained models and selected thresholds are held fixed, so the intervals reflect
variation over sequences, not retraining variance.

    uv run python -m foldlink.bootstrap [--dataset NAME] [--replicates N]
"""

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from foldlink import provenance, tables
from foldlink.ablation import GROUPS, LABELS, REPORTS_DIR
from foldlink.cluster import SCENES_DIR
from foldlink.data import load_dataset
from foldlink.model import MODELS_DIR

BASELINE = "hist_bhattacharyya"
SCENE_COLUMN = "scene_average_recall95"
REPLICATES = 2000
DIFFERENCES = (("all", "image"), ("all", "box"), ("image", "box"), ("all", BASELINE))


def pair_index(i: np.ndarray, j: np.ndarray, n: int) -> np.ndarray:
    """Position of pair (i, j), i < j, in ``np.triu_indices(n, k=1)`` order."""
    return i * n - i * (i + 1) // 2 + (j - i - 1)


def pair_weights(seq_a: np.ndarray, seq_b: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Weight of each pair given how often each sequence (by position) was drawn.

    Each drawn copy of a sequence is a separate cluster: a within-sequence pair occurs
    once per copy (``m``), a pair across two sequences once per combination of copies
    (``m_a * m_b``). Pairs between two copies of the same sequence are not formed. This
    keeps the expected positive rate equal to the original one; weighting within pairs by
    ``m**2`` would roughly double it and inflate PR-AUC.
    """
    return np.where(seq_a == seq_b, counts[seq_a], counts[seq_a] * counts[seq_b])


def weighted_pair_scores(
    label: np.ndarray, together: np.ndarray, w: np.ndarray
) -> tuple[float, float]:
    """Pair precision and recall of a scene assignment under pair weights."""
    both = (w * (label == 1) * together).sum()
    pred = (w * together).sum()
    true = (w * (label == 1)).sum()
    return (both / pred if pred else 1.0), (both / true if true else 1.0)


def statistics(data: dict, w: np.ndarray) -> dict[str, float]:
    y = data["label"]
    keep = w > 0
    out = {}
    for name, score in data["scores"].items():
        out[f"pr_auc_{name}"] = float(
            average_precision_score(y[keep], score[keep], sample_weight=w[keep])
        )
    for group, together in data["together"].items():
        p, r = weighted_pair_scores(y, together, w)
        out[f"scene_precision_{group}"], out[f"scene_recall_{group}"] = p, r
    for a, b in DIFFERENCES:
        out[f"pr_auc_{a}_minus_{b}"] = out[f"pr_auc_{a}"] - out[f"pr_auc_{b}"]
    out["scene_precision_image_minus_all"] = (
        out["scene_precision_image"] - out["scene_precision_all"]
    )
    return out


def bootstrap(data: dict, n_seq: int, replicates: int, seed: int = 0) -> dict:
    """Point estimates and percentile intervals over sequence resamples."""
    rng = np.random.default_rng(seed)
    point = statistics(data, np.ones(len(data["label"])))
    samples = {k: [] for k in point}
    for r in range(replicates):
        counts = np.bincount(rng.integers(0, n_seq, n_seq), minlength=n_seq)
        w = pair_weights(data["seq_a"], data["seq_b"], counts).astype(np.float64)
        for k, v in statistics(data, w).items():
            samples[k].append(v)
        if (r + 1) % 200 == 0:
            print(f"[bootstrap] replicate {r + 1}/{replicates}", flush=True)
    summary = {}
    for k, v in samples.items():
        v = np.array(v)
        entry = {"estimate": point[k], "ci95": [float(np.percentile(v, 2.5)),
                                                float(np.percentile(v, 97.5))]}  # fmt: skip
        if "_minus_" in k:
            entry["share_positive"] = float((v > 0).mean())
        summary[k] = entry
    return summary


def load(dataset: str) -> tuple[dict, int, list[Path]]:
    """Aligned out-of-fold scores, scene co-membership and sequence positions."""
    records = load_dataset(dataset)
    groups = np.array([r.group_id for r in records])
    sequences, seq_of_image = np.unique(groups, return_inverse=True)
    inputs, scores, together = [], {}, {}
    ref: dict[str, np.ndarray] = {}
    for group in GROUPS:
        oof_path = MODELS_DIR / f"pairwise_{dataset}_{group}" / "oof.npz"
        scenes_path = SCENES_DIR / f"pairwise_{dataset}_{group}" / "scenes.csv"
        inputs += [oof_path, scenes_path]
        oof = tables.read_arrays(oof_path)
        if not ref:
            ref = oof
        elif not (np.array_equal(oof["i"], ref["i"]) and np.array_equal(oof["j"], ref["j"])):
            raise ValueError(f"{oof_path} covers different pairs than the other runs")
        scores[group] = oof["p"].astype(np.float64)
        with open(scenes_path, newline="") as f:
            scene = {row["image_id"]: int(row[SCENE_COLUMN]) for row in csv.DictReader(f)}
        labels = np.array([scene[r.image_id] for r in records])
        together[group] = labels[ref["i"]] == labels[ref["j"]]

    pairs_path = tables.FEATURES_DIR / f"pairs_{dataset}.npz"
    inputs.append(pairs_path)
    pairs = tables.read_arrays(pairs_path)
    col = pairs["feature_names"].tolist().index(BASELINE)
    idx = pair_index(ref["i"].astype(np.int64), ref["j"].astype(np.int64), len(records))
    scores[BASELINE] = pairs["X"][idx, col].astype(np.float64)  # a similarity

    data = {
        "label": ref["label"].astype(np.int8),
        "seq_a": seq_of_image[ref["i"]],
        "seq_b": seq_of_image[ref["j"]],
        "scores": scores,
        "together": together,
    }
    return data, len(sequences), inputs


def table(summary: dict) -> str:
    def ci(k, digits=3):
        e = summary[k]
        lo, hi = e["ci95"]
        return f"{e['estimate']:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"

    lines = ["| Quantity | Estimate [95 % CI] | Share of replicates > 0 |", "|---|---|---|"]
    for g in GROUPS:
        lines.append(f"| PR-AUC, {LABELS[g].lower()} | {ci(f'pr_auc_{g}')} | |")
    lines.append(f"| PR-AUC, best single feature | {ci(f'pr_auc_{BASELINE}')} | |")
    names = {"all": "all features", "image": "image only", "box": "box only",
             BASELINE: "best single feature"}  # fmt: skip
    for a, b in DIFFERENCES:
        k = f"pr_auc_{a}_minus_{b}"
        lines.append(f"| Δ PR-AUC, {names[a]} − {names[b]} | {ci(k)} "
                     f"| {summary[k]['share_positive']:.1%} |")  # fmt: skip
    for g in ("image", "all"):
        lines.append(f"| Scene pair precision (recall floor), {names[g]} "
                     f"| {ci(f'scene_precision_{g}')} | |")  # fmt: skip
        lines.append(f"| Scene pair recall (recall floor), {names[g]} "
                     f"| {ci(f'scene_recall_{g}')} | |")  # fmt: skip
    k = "scene_precision_image_minus_all"
    lines.append(f"| Δ scene pair precision, image only − all features | {ci(k)} "
                 f"| {summary[k]['share_positive']:.1%} |")  # fmt: skip
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Sequence-level bootstrap of the ablation.")
    ap.add_argument("--dataset", default="cvc-clinicDB")
    ap.add_argument("--replicates", type=int, default=REPLICATES)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    data, n_seq, inputs = load(args.dataset)
    target = REPORTS_DIR / f"bootstrap_{args.dataset}"
    if target.exists():
        print(f"{target} exists; move it away to rerun", file=sys.stderr)
        return 1
    tmp = target.with_name(f".{target.name}.partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)

    summary = bootstrap(data, n_seq, args.replicates, args.seed)
    (tmp / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (tmp / "table.md").write_text(table(summary))
    provenance.write(tmp / "provenance.json", vars(args) | {"sequences": n_seq},
                     inputs=inputs)  # fmt: skip
    tmp.rename(target)
    print(table(summary), end="", flush=True)
    print(f"done -> {target}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
