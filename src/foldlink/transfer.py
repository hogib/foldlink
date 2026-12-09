"""Protocol A (freeze-2): does scene recovery learned on ClinicDB transfer to a new dataset?

Every method is fixed on CVC-ClinicDB and applied once to the held-out dataset, whose
patient ids are the reference grouping:

- ``foldlink``: the frozen configuration (``infer.FROZEN``: image-feature classifier
  trained on all ClinicDB pairs, average linkage, threshold 0.15)
- ``histogram``, ``phash``, ``dinov2``: the baseline similarity, average linkage at the
  recall-floor deploy threshold chosen on all ClinicDB folds
- ``hdbscan``: DINOv2 distances, HDBSCAN with the ``min_cluster_size`` of best mean ARI
  over all ClinicDB folds

Scores: ARI, pair precision and pair recall against the patients, with 95 % intervals
from a bootstrap over patients (2,000 replicates; pair weights as in ``bootstrap``), and
paired differences from foldlink. A patient may have several polyps, so recall against
patients is a lower bound on recall against scenes. Secondary reference: visits, i.e.
patient x the date that leads each FAR file name (``YYYY-MM-DD...``); 39 of the 187
polyp patients have frames from more than one date. The bootstrap still resamples
patients.

Needs the image features and DINOv2 embeddings of the dataset first:

    uv run python -m foldlink.images far-polyp-seg
    uv run --extra seg python -m foldlink.baselines embed --dataset far-polyp-seg
    uv run python -m foldlink.transfer --dataset far-polyp-seg
"""

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np

from foldlink import provenance, tables
from foldlink.baselines import (
    DATASET as REFERENCE,
    OOF,
    embed_path,
    hdbscan_deploy_size,
    hdbscan_labels,
    similarity,
)
from foldlink.bootstrap import pair_weights, weighted_pair_scores
from foldlink.cluster import SCENES_DIR, cluster, evaluate
from foldlink.data import load_dataset
from foldlink.infer import FROZEN, load_model, probability_matrix, within_scenes

METHODS = ("foldlink", "histogram", "phash", "dinov2", "hdbscan")
REPLICATES = 2000


def deploy_threshold(name: str) -> float:
    metrics = SCENES_DIR / f"baseline_{name}_{REFERENCE}" / "metrics.json"
    return float(json.loads(metrics.read_text())["average_recall95"]["deploy_threshold"])


def scenes(dataset: str) -> tuple[dict[str, np.ndarray], dict, list[Path]]:
    """Scene labels of every method on ``dataset`` and the settings used."""
    feats = tables.FEATURES_DIR / f"image_{dataset}.npz"
    data = tables.read_arrays(feats)
    model_dir = Path(FROZEN["model_dir"])
    booster, names = load_model(model_dir)
    out = {"foldlink": within_scenes(probability_matrix(booster, names, data),
                                     FROZEN["method"], FROZEN["threshold"])}  # fmt: skip
    settings = {"foldlink": FROZEN}
    for name in ("histogram", "phash", "dinov2"):
        t = deploy_threshold(name)
        out[name] = cluster(similarity(name, dataset), "average", t)
        settings[name] = {"method": "average", "threshold": t}
    ref = load_dataset(REFERENCE)
    size = hdbscan_deploy_size(similarity("dinov2", REFERENCE), tables.read_arrays(OOF),
                               np.array([r.group_id for r in ref]))  # fmt: skip
    out["hdbscan"] = hdbscan_labels(similarity("dinov2", dataset), size)
    settings["hdbscan"] = {"min_cluster_size": size}
    inputs = [feats, embed_path(dataset), model_dir / "final.txt", OOF, embed_path(REFERENCE)]
    inputs += [SCENES_DIR / f"baseline_{n}_{REFERENCE}" / "metrics.json"
               for n in ("histogram", "phash", "dinov2")]  # fmt: skip
    return out, settings, inputs


def visits(paths: list[Path], groups: np.ndarray) -> np.ndarray | None:
    """Group x leading date of the file name; None if any name lacks a date."""
    dates = [re.match(r"(\d{4}-\d{2}-\d{2})", p.name) for p in paths]
    if not all(dates):
        return None
    keys = [f"{g}/{d.group(1)}" for g, d in zip(groups, dates)]
    return np.unique(keys, return_inverse=True)[1]


def score(groups: np.ndarray, labels: dict[str, np.ndarray], replicates=REPLICATES, seed=0,
          truth: np.ndarray | None = None):
    """Pair precision/recall per method with a bootstrap over groups, paired across
    methods; differences are method minus foldlink. ``truth`` (default: the groups) is
    the reference grouping; it must nest within the groups."""
    truth = groups if truth is None else truth
    uniq, g = np.unique(groups, return_inverse=True)
    i, j = np.triu_indices(len(groups), 1)
    y = (truth[i] == truth[j]).astype(np.int8)
    together = {m: lab[i] == lab[j] for m, lab in labels.items()}
    rng = np.random.default_rng(seed)
    boot = {m: np.empty((replicates, 2)) for m in labels}
    for r in range(replicates):
        counts = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
        w = pair_weights(g[i], g[j], counts).astype(float)
        for m, t in together.items():
            boot[m][r] = weighted_pair_scores(y, t, w)
    summary = {}
    for m, lab in labels.items():
        e = evaluate(truth, lab)
        entry = {"ari": e["ari"], "scenes": e["scenes"], "groups": e["sequences"],
                 "pair_precision": e["pair_precision"], "pair_recall": e["pair_recall"],
                 "precision_ci95": np.percentile(boot[m][:, 0], [2.5, 97.5]).tolist(),
                 "recall_ci95": np.percentile(boot[m][:, 1], [2.5, 97.5]).tolist()}  # fmt: skip
        if m != "foldlink" and "foldlink" in boot:
            d = boot[m] - boot["foldlink"]
            entry |= {"precision_minus_foldlink_ci95": np.percentile(d[:, 0], [2.5, 97.5]).tolist(),
                      "recall_minus_foldlink_ci95": np.percentile(d[:, 1], [2.5, 97.5]).tolist()}  # fmt: skip
        summary[m] = entry
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Transfer of scene recovery (protocol A).")
    ap.add_argument("--dataset", required=True)
    args = ap.parse_args(argv)
    records = load_dataset(args.dataset)  # refuses a held-out set before its freeze
    groups = np.array([r.group_id for r in records])
    if any(g is None for g in groups):
        raise ValueError(f"{args.dataset} has no groups to score against")
    data = tables.read_arrays(tables.FEATURES_DIR / f"image_{args.dataset}.npz")
    emb = tables.read_arrays(embed_path(args.dataset))
    ids = [r.image_id for r in records]
    if data["image_id"].tolist() != ids or emb["image_id"].tolist() != ids:
        raise ValueError("features or embeddings are not aligned with the dataset records")
    target = SCENES_DIR / f"transfer_{args.dataset}"
    if target.exists():
        print(f"{target} exists; move it away to rerun", file=sys.stderr)
        return 1
    labels, settings, inputs = scenes(args.dataset)
    visit = visits([r.image_path for r in records], groups)
    summary = {"settings": settings, "images": len(records),
               "groups": int(len(np.unique(groups))), "methods": score(groups, labels)}  # fmt: skip
    if visit is not None:
        summary |= {"visits": int(len(np.unique(visit))),
                    "methods_vs_visits": score(groups, labels, truth=visit)}  # fmt: skip
    tmp = target.with_name(f".{target.name}.partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    rows = [{"image_id": r.image_id, "group_id": int(r.group_id),
             "visit_id": -1 if visit is None else int(visit[k]),
             "path": str(r.image_path.relative_to(r.image_path.parents[2]))}
            | {f"scene_{m}": int(labels[m][k]) for m in METHODS}
            for k, r in enumerate(records)]  # fmt: skip
    tables.write(tmp / "scenes.csv", rows, params=vars(args), inputs=inputs)
    (tmp / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    provenance.write(tmp / "provenance.json", vars(args) | {"settings": settings}, inputs=inputs)
    tmp.rename(target)
    for m, e in summary["methods"].items():
        print(f"{m:10s} ARI {e['ari']:.3f} prec {e['pair_precision']:.3f} "
              f"{np.round(e['precision_ci95'], 3)} rec {e['pair_recall']:.3f} "
              f"{np.round(e['recall_ci95'], 3)} scenes {e['scenes']}/{e['groups']}", flush=True)  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
