"""WP5: cluster pairwise same-scene probabilities into scenes.

Methods, both on a matrix ``P`` of pair probabilities over a set of images:

- ``cc``: connected components of the graph with an edge wherever ``P >= t``.
- ``average``: average-linkage agglomerative clustering on ``1 - P``, cut so that the
  mean probability between merged clusters is at least ``t``. Less prone than ``cc`` to
  chaining two scenes through a single false-positive edge.

Evaluation on CVC-ClinicDB uses the out-of-fold predictions of WP4. Each outer fold is
clustered on its own: its pairs are complete (every pair of its images has an
out-of-fold probability) and come from a model that never saw those images. The
threshold for fold k is the one with the best mean ARI on the *other* folds, so no
fold's labels choose its own threshold. Three selection objectives are compared:

- ``ari``: best mean ARI (balanced agreement with the sequences)
- ``f2``: best F2 of pair precision and recall, weighting recall four times as much
- ``recall95``: the strictest threshold keeping pair recall >= 0.95

For leakage prevention, splitting a sequence is the harmful error (duplicates end up on
both sides of a split), while merging sequences only coarsens the folds; the last two
objectives reflect that. ``deploy_threshold`` (the objective's choice over all folds) is
the value to use on new datasets.

Metrics per fold and pooled over all images:

- ARI and NMI against the sequence ids
- pair precision / recall: of the image pairs placed in one scene, the share that truly
  share a sequence, and of the truly same-sequence pairs, the share placed together.
  For leakage, recall matters most: ``1 - recall`` is the share of duplicate pairs a
  scene-grouped split would still separate.

    uv run python -m foldlink.cluster [--dataset NAME] [--model DIR]
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from foldlink import provenance, tables
from foldlink.data import load_dataset
from foldlink.model import MODELS_DIR

SCENES_DIR = Path("data/scenes")
METHODS = ("cc", "average")
THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.05), 2)
OBJECTIVES = ("ari", "f2", "recall95")


def prob_matrix(n: int, i: np.ndarray, j: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Symmetric n x n probability matrix (diagonal 1). Raises if any pair is missing."""
    P = np.full((n, n), np.nan)
    P[i, j] = P[j, i] = p
    np.fill_diagonal(P, 1.0)
    if np.isnan(P).any():
        raise ValueError("probability matrix is incomplete")
    return P


def cluster(P: np.ndarray, method: str, threshold: float) -> np.ndarray:
    """Scene label per image (0-based, consecutive)."""
    n = len(P)
    if n == 1:
        return np.zeros(1, dtype=int)
    if method == "cc":
        _, labels = connected_components(csr_matrix(P >= threshold), directed=False)
        return labels
    if method == "average":
        Z = linkage(squareform(1 - P, checks=False), method="average")
        labels = fcluster(Z, t=1 - threshold, criterion="distance")
        return np.unique(labels, return_inverse=True)[1]
    raise ValueError(f"unknown method {method!r}")


def _pairs_together(labels: np.ndarray) -> int:
    counts = np.unique(labels, return_counts=True)[1]
    return int((counts * (counts - 1) // 2).sum())


def evaluate(true: np.ndarray, pred: np.ndarray) -> dict:
    together_pred = _pairs_together(pred)
    together_true = _pairs_together(true)
    joint = np.unique(np.stack([true, pred]), axis=1, return_counts=True)[1]
    together_both = int((joint * (joint - 1) // 2).sum())
    return {
        "ari": float(adjusted_rand_score(true, pred)),
        "nmi": float(normalized_mutual_info_score(true, pred)),
        "pair_precision": together_both / together_pred if together_pred else 1.0,
        "pair_recall": together_both / together_true if together_true else 1.0,
        "scenes": int(len(np.unique(pred))),
        "sequences": int(len(np.unique(true))),
        "pairs_both": together_both,
        "pairs_pred": together_pred,
        "pairs_true": together_true,
    }


def fold_matrices(oof: dict[str, np.ndarray], groups: np.ndarray) -> list[dict]:
    """Per outer fold: global image indices, their true groups and the matrix P."""
    folds = []
    for k in np.unique(oof["fold"]):
        sel = oof["fold"] == k
        i, j = oof["i"][sel], oof["j"][sel]
        images = np.union1d(i, j)
        local = np.searchsorted(images, [i, j])
        folds.append({
            "fold": int(k), "images": images, "true": groups[images],
            "P": prob_matrix(len(images), local[0], local[1], oof["p"][sel]),
        })  # fmt: skip
    return folds


def sweep(folds: list[dict], method: str, thresholds=THRESHOLDS) -> list[list[dict]]:
    """``evaluate`` result per fold and threshold."""
    return [
        [evaluate(f["true"], cluster(f["P"], method, t)) for t in thresholds]
        for f in folds
    ]


def _micro(cells: list[dict]) -> tuple[float, float]:
    """Pair precision and recall from pair counts summed over folds."""
    both = sum(c["pairs_both"] for c in cells)
    pred = sum(c["pairs_pred"] for c in cells)
    true = sum(c["pairs_true"] for c in cells)
    return (both / pred if pred else 1.0), (both / true if true else 1.0)


def objective_curve(
    grid: list[list[dict]], folds: list[int], objective: str
) -> np.ndarray:
    """Score per threshold over the given folds; higher is better.

    - ``ari``: mean ARI.
    - ``f2``: F2 of pair precision and recall (recall weighted 4x), counts pooled.
    - ``recall95``: the threshold index (grid is increasing) where pooled pair recall
      >= 0.95, else -inf,
      i.e. the strictest threshold that still keeps 95 % of duplicate pairs together.
    """
    n_t = len(grid[0])
    scores = np.empty(n_t)
    for t in range(n_t):
        cells = [grid[k][t] for k in folds]
        if objective == "ari":
            scores[t] = np.mean([c["ari"] for c in cells])
            continue
        precision, recall = _micro(cells)
        if objective == "f2":
            denom = 4 * precision + recall
            scores[t] = 5 * precision * recall / denom if denom else 0.0
        elif objective == "recall95":
            scores[t] = t if recall >= 0.95 else -np.inf
        else:
            raise ValueError(f"unknown objective {objective!r}")
    return scores


def select_thresholds(
    grid: list[list[dict]], objective: str = "ari", thresholds=THRESHOLDS
) -> list[float]:
    """For each fold, the best threshold by ``objective`` over the *other* folds. When
    ``recall95`` is reachable nowhere, the lowest threshold is used."""
    chosen = []
    for k in range(len(grid)):
        others = [f for f in range(len(grid)) if f != k]
        chosen.append(float(thresholds[int(np.argmax(objective_curve(grid, others, objective)))]))
    return chosen


def run(oof: dict[str, np.ndarray], groups: np.ndarray, thresholds=THRESHOLDS) -> dict:
    """Cross-validated clustering for every method and objective."""
    folds = fold_matrices(oof, groups)
    everything = list(range(len(folds)))
    results = {}
    for method in METHODS:
        grid = sweep(folds, method, thresholds)
        for objective in OBJECTIVES:
            chosen = select_thresholds(grid, objective, thresholds)
            scene = np.full(len(groups), -1)
            per_fold = []
            offset = 0
            for f, t in zip(folds, chosen):
                pred = cluster(f["P"], method, t)
                per_fold.append({"fold": f["fold"], "threshold": t} | evaluate(f["true"], pred))
                scene[f["images"]] = pred + offset  # scene ids unique across folds
                offset += pred.max() + 1
            done = scene >= 0
            curve = objective_curve(grid, everything, objective)
            key = f"{method}_{objective}"
            results[key] = {
                "method": method,
                "objective": objective,
                "folds": per_fold,
                "pooled": evaluate(groups[done], scene[done]),
                "deploy_threshold": float(thresholds[int(np.argmax(curve))]),
                "curve": {f"{t:.2f}": {"ari": float(np.mean([grid[k][n]["ari"] for k in everything])),
                                       "pair_precision": _micro([grid[k][n] for k in everything])[0],
                                       "pair_recall": _micro([grid[k][n] for k in everything])[1]}
                          for n, t in enumerate(thresholds)},
                "scene": scene,
            }  # fmt: skip
            pooled = results[key]["pooled"]
            print(f"[{key}] thresholds {chosen} pooled ARI {pooled['ari']:.3f} "
                  f"NMI {pooled['nmi']:.3f} pair precision {pooled['pair_precision']:.3f} "
                  f"recall {pooled['pair_recall']:.3f} scenes {pooled['scenes']}/"
                  f"{pooled['sequences']}", flush=True)  # fmt: skip
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Cluster out-of-fold pair probabilities.")
    ap.add_argument("--dataset", default="cvc-clinicDB")
    ap.add_argument("--model", default=None, help="model dir (default: all features)")
    args = ap.parse_args(argv)

    model_dir = Path(args.model or MODELS_DIR / f"pairwise_{args.dataset}_all")
    oof_path = model_dir / "oof.npz"
    records = load_dataset(args.dataset)
    if any(r.group_id is None for r in records):
        print(f"{args.dataset} has no sequence ids to evaluate against", file=sys.stderr)
        return 1
    groups = np.array([r.group_id for r in records])
    oof = tables.read_arrays(oof_path)

    target = SCENES_DIR / model_dir.name
    if target.exists():
        print(f"{target} exists; move it away to rerun", file=sys.stderr)
        return 1
    tmp = target.with_name(f".{target.name}.partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)

    results = run(oof, groups)
    rows = [
        {"image_id": r.image_id, "sequence_id": r.group_id}
        | {f"scene_{key}": int(res["scene"][k]) for key, res in results.items()}
        for k, r in enumerate(records)
        if all(res["scene"][k] >= 0 for res in results.values())
    ]
    if not rows:
        print("no image was clustered", file=sys.stderr)
        return 1
    tables.write(tmp / "scenes.csv", rows, params=vars(args), inputs=[oof_path])
    metrics = {m: {k: v for k, v in res.items() if k != "scene"} for m, res in results.items()}
    (tmp / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    provenance.write(tmp / "provenance.json", vars(args) | {"thresholds": THRESHOLDS.tolist()},
                     inputs=[oof_path])  # fmt: skip
    tmp.rename(target)
    print(f"done: {len(rows)} images -> {target}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
