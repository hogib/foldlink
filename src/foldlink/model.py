"""WP4: pairwise same-scene classifier (LightGBM) with group-aware cross-validation.

Sequences (``group_id``) are assigned to folds with ``GroupKFold``. For each fold, the
validation pairs are those with *both* images in the fold's sequences and the training
pairs those with both images in the other sequences. Pairs that straddle the boundary
are dropped from both sides, so no validation image is ever seen during training.

The number of boosting rounds is chosen by nested CV: within each outer training split,
an inner grouped CV over the training sequences only (``INNER_FOLDS`` folds, up to
``ROUNDS`` steps) picks the round with the lowest mean inner validation log loss. The
outer validation pairs are logged for monitoring and never used for any choice. The
final model selects its rounds the same way over all sequences.

Outputs (``data/models/pairwise_<dataset>_<features>/``, written under a temporary name
and renamed when complete):

- ``oof.npz``: out-of-fold probability for every validation pair, with its fold
- ``fold_<k>.txt``: the model of each fold
- ``final.txt``: a model trained on all labelled pairs, for inference on other datasets
- ``metrics.json``: per-fold and pooled PR-AUC / ROC-AUC, and the best single feature
  on the same pairs as a baseline
- ``provenance.json``

    uv run python -m foldlink.model [--dataset NAME] [--features all|box|image]
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from foldlink import provenance, tables
from foldlink.pairs import SIMILARITIES

MODELS_DIR = Path("data/models")

IMAGE_FEATURES = frozenset(
    {"dhash_hamming", "phash_hamming", "hist_l1", "hist_bhattacharyya", "thumb_corr"}
)

PARAMS = {
    "objective": "binary",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_data_in_leaf": 50,
    "feature_fraction": 0.9,
    "seed": 0,
    "deterministic": True,
    "num_threads": 4,
    "verbose": -1,
}
ROUNDS = 300  # upper bound; the actual count is selected by inner CV
FOLDS = 5
INNER_FOLDS = 4


def select_features(names: list[str], group: str) -> list[int]:
    """Column indices for a feature group: ``all``, ``box`` or ``image``."""
    if group == "all":
        return list(range(len(names)))
    if group == "image":
        return [k for k, n in enumerate(names) if n in IMAGE_FEATURES]
    if group == "box":
        return [k for k, n in enumerate(names) if n not in IMAGE_FEATURES]
    raise ValueError(f"unknown feature group {group!r}")


def sequence_folds(groups: np.ndarray, n_folds: int = FOLDS) -> dict[int, int]:
    """Map each sequence id to a fold, balancing the number of images per fold."""
    folds = {}
    splitter = GroupKFold(n_splits=n_folds)
    for fold, (_, val) in enumerate(splitter.split(groups, groups=groups)):
        for g in np.unique(groups[val]):
            folds[int(g)] = fold
    return folds


def pair_folds(
    group_a: np.ndarray, group_b: np.ndarray, folds: dict[int, int]
) -> np.ndarray:
    """Fold of each pair, or -1 when its two images fall in different folds."""
    fa = np.array([folds[int(g)] for g in group_a])
    fb = np.array([folds[int(g)] for g in group_b])
    return np.where(fa == fb, fa, -1)


class StepLogger:
    """LightGBM callback: one line per boosting step with losses, lr, speed and ETA."""

    def __init__(self, tag: str, rounds: int, lr: float):
        self.tag, self.rounds, self.lr = tag, rounds, lr
        self.start = time.monotonic()

    def __call__(self, env: lgb.callback.CallbackEnv) -> None:
        step = env.iteration - env.begin_iteration + 1
        losses = " ".join(f"{data}_{metric} {value:.5f}"
                          for data, metric, value, _ in env.evaluation_result_list)  # fmt: skip
        elapsed = time.monotonic() - self.start
        speed = step / elapsed if elapsed > 0 else float("inf")
        eta = (self.rounds - step) / speed
        print(f"[{self.tag}] step {step}/{self.rounds} {losses} lr {self.lr:g} "
              f"{speed:.1f} it/s eta {eta:.0f}s", flush=True)  # fmt: skip


def train(
    X: np.ndarray,
    y: np.ndarray,
    tag: str,
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    rounds: int = ROUNDS,
    params: dict | None = None,
    record: dict | None = None,
) -> lgb.Booster:
    """Train for exactly ``rounds`` steps. ``record`` receives the per-step losses."""
    params = PARAMS | (params or {})
    train_set = lgb.Dataset(X, y, free_raw_data=False)
    valid_sets, valid_names = [train_set], ["train"]
    if X_val is not None:
        valid_sets.append(lgb.Dataset(X_val, y_val, reference=train_set))
        valid_names.append("val")
    callbacks = [StepLogger(tag, rounds, params["learning_rate"])]
    if record is not None:
        callbacks.append(lgb.record_evaluation(record))
    return lgb.train(
        params | {"metric": "binary_logloss"},
        train_set,
        num_boost_round=rounds,
        valid_sets=valid_sets,
        valid_names=valid_names,
        callbacks=callbacks,
    )


def select_rounds(
    X: np.ndarray,
    y: np.ndarray,
    group_a: np.ndarray,
    group_b: np.ndarray,
    image_groups: np.ndarray,
    tag: str,
    n_folds: int = INNER_FOLDS,
    max_rounds: int = ROUNDS,
    params: dict | None = None,
) -> tuple[int, np.ndarray]:
    """Pick the number of boosting rounds by grouped CV over the sequences present in
    ``group_a``/``group_b`` only: the round with the lowest mean validation log loss.

    Called on an outer training split, this never sees the outer validation pairs.
    Returns the chosen round count and the mean validation curve.
    """
    sequences = np.union1d(group_a, group_b)
    folds = sequence_folds(image_groups[np.isin(image_groups, sequences)], n_folds)
    fold = pair_folds(group_a, group_b, folds)
    curves = []
    for k in range(n_folds):
        val, trn = fold == k, (fold != k) & (fold >= 0)
        record: dict = {}
        train(X[trn], y[trn], f"{tag} inner {k}", X[val], y[val], max_rounds, params,
              record)  # fmt: skip
        curves.append(record["val"]["binary_logloss"])
    curve = np.mean(curves, axis=0)
    best = int(np.argmin(curve)) + 1
    print(f"[{tag}] selected {best} rounds (inner val log loss {curve[best - 1]:.5f})",
          flush=True)  # fmt: skip
    return best, curve


def scores(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    return {
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "pairs": int(len(y)),
        "positives": int(y.sum()),
    }


def best_single_feature(
    X: np.ndarray, y: np.ndarray, names: list[str]
) -> dict[str, float | str]:
    """Best single feature by PR-AUC on the given pairs (the baseline to beat)."""
    best_ap, best = -1.0, {}
    for k, name in enumerate(names):
        x = X[:, k].astype(np.float64)
        ok = ~np.isnan(x)
        s = x[ok] if name in SIMILARITIES else -x[ok]
        ap = float(average_precision_score(y[ok], s))
        if ap > best_ap:
            best_ap = ap
            best = {"feature": name, "pr_auc": ap, "roc_auc": float(roc_auc_score(y[ok], s))}
    return best


def cross_validate(
    pairs: dict[str, np.ndarray],
    features: str = "all",
    n_folds: int = FOLDS,
    max_rounds: int = ROUNDS,
    out: Path | None = None,
    params: dict | None = None,
    inner_folds: int = INNER_FOLDS,
) -> dict:
    """Group-aware CV with nested round selection. Returns metrics, out-of-fold
    predictions and what ``train_final`` needs; saves fold models to ``out`` if given."""
    labelled = pairs["label"] >= 0
    names_all = pairs["feature_names"].tolist()
    cols = select_features(names_all, features)
    names = [names_all[k] for k in cols]
    X = pairs["X"][labelled][:, cols]
    y = pairs["label"][labelled].astype(np.int8)
    ga, gb = pairs["group_a"][labelled], pairs["group_b"][labelled]

    image_groups = np.full(len(pairs["image_id"]), -1, dtype=np.int64)
    image_groups[pairs["i"][labelled]] = ga
    image_groups[pairs["j"][labelled]] = gb
    folds = sequence_folds(image_groups[image_groups >= 0], n_folds)
    fold = pair_folds(ga, gb, folds)
    oof = np.full(len(y), np.nan)
    per_fold = []
    for k in range(n_folds):
        val, trn = fold == k, (fold != k) & (fold >= 0)
        rounds, _ = select_rounds(X[trn], y[trn], ga[trn], gb[trn], image_groups,
                                  f"fold {k}", inner_folds, max_rounds, params)  # fmt: skip
        model = train(X[trn], y[trn], f"fold {k}", X[val], y[val], rounds, params)
        oof[val] = model.predict(X[val])
        if out is not None:
            model.save_model(str(out / f"fold_{k}.txt"))
        per_fold.append(scores(y[val], oof[val]) | {
            "train_pairs": int(trn.sum()),
            "rounds": rounds,
            "sequences": sorted(g for g, f in folds.items() if f == k),
        })  # fmt: skip
        print(f"[fold {k}] PR-AUC {per_fold[-1]['pr_auc']:.4f} "
              f"ROC-AUC {per_fold[-1]['roc_auc']:.4f}", flush=True)  # fmt: skip

    done = fold >= 0
    metrics = {
        "features": features,
        "feature_names": names,
        "folds": per_fold,
        "pooled": scores(y[done], oof[done]),
        "baseline_best_single_feature": best_single_feature(X[done], y[done], names),
        "dropped_straddling_pairs": int((~done).sum()),
    }
    idx = np.flatnonzero(labelled)[done]
    predictions = {
        "i": pairs["i"][idx],
        "j": pairs["j"][idx],
        "label": y[done],
        "fold": fold[done].astype(np.int8),
        "p": oof[done].astype(np.float32),
    }
    return {
        "metrics": metrics, "oof": predictions, "names": names, "X": X, "y": y,
        "group_a": ga, "group_b": gb, "image_groups": image_groups,
    }  # fmt: skip


def train_final(
    result: dict,
    max_rounds: int = ROUNDS,
    params: dict | None = None,
    inner_folds: int = INNER_FOLDS,
) -> tuple[lgb.Booster, int]:
    """Model on all labelled pairs, rounds selected by grouped CV over all sequences."""
    X, y = result["X"], result["y"]
    rounds, _ = select_rounds(X, y, result["group_a"], result["group_b"],
                              result["image_groups"], "final", inner_folds, max_rounds,
                              params)  # fmt: skip
    return train(X, y, "final", rounds=rounds, params=params), rounds


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train the pairwise same-scene classifier.")
    ap.add_argument("--dataset", default="cvc-clinicDB")
    ap.add_argument("--features", default="all", choices=["all", "box", "image"])
    ap.add_argument("--folds", type=int, default=FOLDS)
    ap.add_argument("--inner-folds", type=int, default=INNER_FOLDS)
    ap.add_argument("--max-rounds", type=int, default=ROUNDS)
    args = ap.parse_args(argv)

    pairs_path = tables.FEATURES_DIR / f"pairs_{args.dataset}.npz"
    target = MODELS_DIR / f"pairwise_{args.dataset}_{args.features}"
    if target.exists():
        print(f"{target} exists; move it away to retrain", file=sys.stderr)
        return 1
    tmp = target.with_name(f".{target.name}.partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)

    pairs = tables.read_arrays(pairs_path)
    t0 = time.monotonic()
    result = cross_validate(pairs, args.features, args.folds, args.max_rounds, out=tmp,
                            inner_folds=args.inner_folds)  # fmt: skip
    final, final_rounds = train_final(result, args.max_rounds, inner_folds=args.inner_folds)
    final.save_model(str(tmp / "final.txt"))

    metrics = result["metrics"] | {
        "final_rounds": final_rounds,
        "seconds": round(time.monotonic() - t0, 1),
    }
    if metrics["pooled"]["pairs"] == 0:
        print("no validation pairs produced", file=sys.stderr)
        return 1
    with open(tmp / "oof.npz", "wb") as f:
        np.savez_compressed(f, **result["oof"])
    (tmp / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    provenance.write(
        tmp / "provenance.json",
        {**vars(args), "params": PARAMS},
        inputs=[pairs_path],
    )
    tmp.rename(target)

    pooled, base = metrics["pooled"], metrics["baseline_best_single_feature"]
    print(f"done: pooled PR-AUC {pooled['pr_auc']:.4f} ROC-AUC {pooled['roc_auc']:.4f} "
          f"({pooled['pairs']} pairs); best single feature {base['feature']} "
          f"PR-AUC {base['pr_auc']:.4f} ROC-AUC {base['roc_auc']:.4f} -> {target}",
          flush=True)  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
