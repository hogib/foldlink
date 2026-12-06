"""Apply the frozen foldlink configuration to a dataset without sequence ids.

Frozen configuration (see PROTOCOL.md): image features only, the pairwise model trained
on all CVC-ClinicDB pairs (``final.txt`` of ``pairwise_cvc-clinicDB_image``), average
linkage, threshold 0.15 (the recall-floor deploy threshold).

For a dataset it writes, to ``data/scenes/frozen_<dataset>/``:

- ``scenes.csv``: ``image_id, scene_id`` and, against a reference dataset, the highest
  same-scene probability to any reference image, that image's id, and whether the image
  counts as a cross-dataset duplicate (probability >= the threshold)
- ``summary.json`` and ``provenance.json``

Held-out datasets are refused unless HEAD carries a git tag starting with ``freeze``:
this code must not be able to touch a test set before the freeze is declared.

    uv run python -m foldlink.infer --dataset cvc-colonDB --reference cvc-clinicDB
"""

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import lightgbm as lgb
import numpy as np

from foldlink import provenance, tables
from foldlink.cluster import SCENES_DIR, cluster
from foldlink.data import load_dataset
from foldlink.model import MODELS_DIR
from foldlink.pairs import image_feature_matrices

FROZEN = {
    "model_dir": str(MODELS_DIR / "pairwise_cvc-clinicDB_image"),
    "method": "average",
    "threshold": 0.15,
}
HELD_OUT = frozenset({"cvc-colonDB"})


def freeze_tags() -> list[str]:
    tags = provenance._git("tag", "--points-at", "HEAD") or ""
    return [t for t in tags.split() if t.startswith("freeze")]


def require_freeze(dataset: str) -> None:
    if dataset in HELD_OUT and not freeze_tags():
        raise PermissionError(
            f"{dataset} is held out; tag the frozen commit (git tag freeze-...) first"
        )


def load_model(model_dir: Path) -> tuple[lgb.Booster, list[str]]:
    names = json.loads((model_dir / "metrics.json").read_text())["feature_names"]
    return lgb.Booster(model_file=str(model_dir / "final.txt")), names


def probability_matrix(
    booster: lgb.Booster,
    names: list[str],
    a: dict[str, np.ndarray],
    b: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """P(same scene) for every image of ``a`` against every image of ``b``."""
    mats = image_feature_matrices(a, b)
    missing = set(names) - set(mats)
    if missing:
        raise ValueError(f"model needs features that are not image features: {missing}")
    shape = mats[names[0]].shape
    X = np.column_stack([mats[n].ravel() for n in names]).astype(np.float32)
    return booster.predict(X).reshape(shape)


def within_scenes(P: np.ndarray, method: str, threshold: float) -> np.ndarray:
    P = (P + P.T) / 2  # features are symmetric; average away float noise
    np.fill_diagonal(P, 1.0)
    return cluster(P, method, threshold)


def cross_duplicates(P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each row image: highest probability to any column image, and that column."""
    best = P.argmax(axis=1)
    return P[np.arange(len(P)), best], best


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Frozen foldlink inference.")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--reference", default="cvc-clinicDB")
    args = ap.parse_args(argv)
    require_freeze(args.dataset)

    model_dir = Path(FROZEN["model_dir"])
    booster, names = load_model(model_dir)
    feats = tables.FEATURES_DIR
    data_path = feats / f"image_{args.dataset}.npz"
    ref_path = feats / f"image_{args.reference}.npz"
    data, ref = tables.read_arrays(data_path), tables.read_arrays(ref_path)
    records = load_dataset(args.dataset)
    if data["image_id"].tolist() != [r.image_id for r in records]:
        raise ValueError("image features are not aligned with the dataset records")

    target = SCENES_DIR / f"frozen_{args.dataset}"
    if target.exists():
        print(f"{target} exists; move it away to rerun", file=sys.stderr)
        return 1
    tmp = target.with_name(f".{target.name}.partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)

    t = FROZEN["threshold"]
    scene = within_scenes(probability_matrix(booster, names, data), FROZEN["method"], t)
    max_p, best = cross_duplicates(probability_matrix(booster, names, data, ref))
    rows = [
        {"image_id": r.image_id, "scene_id": int(scene[k]),
         "max_p_reference": float(max_p[k]),
         "nearest_reference_id": str(ref["image_id"][best[k]]),
         "cross_duplicate": int(max_p[k] >= t)}
        for k, r in enumerate(records)
    ]  # fmt: skip
    sizes = Counter(scene.tolist())
    summary = {
        "frozen": FROZEN,
        "freeze_tags": freeze_tags(),
        "images": len(rows),
        "scenes": len(sizes),
        "largest_scene": max(sizes.values()),
        "singletons": sum(1 for v in sizes.values() if v == 1),
        "cross_duplicates": int(sum(r["cross_duplicate"] for r in rows)),
    }
    tables.write(tmp / "scenes.csv", rows, params=vars(args) | FROZEN,
                 inputs=[data_path, ref_path, model_dir / "final.txt"])  # fmt: skip
    (tmp / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    provenance.write(tmp / "provenance.json", vars(args) | FROZEN,
                     inputs=[data_path, ref_path, model_dir / "final.txt"])  # fmt: skip
    tmp.rename(target)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
