"""Unsupervised baselines for scene recovery (no learning from sequence labels).

Each baseline gives a similarity matrix S over the images of a dataset:

- ``histogram``: mean Bhattacharyya coefficient of the RGB histograms
- ``phash``: 1 - Hamming distance / 64 of the perceptual hashes
- ``dinov2``: cosine similarity of DINOv2 ViT-S/14 image embeddings (``embed``)

S is clustered exactly like the foldlink probabilities (``foldlink.cluster.run``): the
same folds as foldlink's out-of-fold pairs, average linkage and connected components, and
thresholds chosen on the other folds by ARI, F2 or the recall floor. As the similarities
are not probabilities, the thresholds are 60 quantiles (0 to 0.999, dense near the
top) of S over the within-fold pairs instead of the grid 0.05 to 0.95. ``dinov2_hdbscan`` clusters the
DINOv2 distances with HDBSCAN, as in frame-clustering work, with ``min_cluster_size``
chosen on the other folds by ARI; noise points become single-image scenes.

    uv run python -m foldlink.baselines embed               # needs the seg extra (GPU host)
    uv run python -m foldlink.baselines scenes --name histogram
    uv run python -m foldlink.baselines compare
"""

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from foldlink import provenance, tables
from foldlink.bootstrap import pair_weights, weighted_pair_scores
from foldlink.cluster import SCENES_DIR, evaluate, fold_matrices, run
from foldlink.data import load_dataset
from foldlink.model import MODELS_DIR
from foldlink.pairs import bhattacharyya_matrix, hamming_matrix

DATASET = "cvc-clinicDB"
NAMES = ("histogram", "phash", "dinov2", "dinov2_hdbscan")
QUANTILES = np.round(1 - np.geomspace(1, 1e-3, 60), 5)  # 0 to 0.999, dense near the top
HDBSCAN_SIZES = (2, 3, 4, 6, 8, 12, 16, 24)
DINO = "vit_small_patch14_dinov2.lvd142m"
OOF = MODELS_DIR / f"pairwise_{DATASET}_image" / "oof.npz"  # folds shared by all configs


def embed_path(dataset: str = DATASET) -> Path:
    return tables.FEATURES_DIR / f"dinov2_{dataset}.npz"


def similarity(name: str, dataset: str = DATASET) -> np.ndarray:
    S = _similarity(name, dataset)
    S = np.clip(S, -1.0, 1.0)  # rounding can push a cosine just above 1
    np.fill_diagonal(S, 1.0)
    return S


def _similarity(name: str, dataset: str) -> np.ndarray:
    if name == "histogram":
        arrays = tables.read_arrays(tables.FEATURES_DIR / f"image_{dataset}.npz")
        return bhattacharyya_matrix(arrays["hist"].astype(np.float64))
    if name == "phash":
        arrays = tables.read_arrays(tables.FEATURES_DIR / f"image_{dataset}.npz")
        return 1 - hamming_matrix(arrays["phash"]) / arrays["phash"].shape[1]
    if name in ("dinov2", "dinov2_hdbscan"):
        e = tables.read_arrays(embed_path(dataset))["embedding"].astype(np.float64)
        e /= np.linalg.norm(e, axis=1, keepdims=True)
        return e @ e.T
    raise ValueError(f"unknown baseline {name!r}")


def oof_with(S: np.ndarray, oof: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """foldlink's out-of-fold pair list with the baseline similarity as score."""
    return {"i": oof["i"], "j": oof["j"], "fold": oof["fold"], "label": oof["label"],
            "p": S[oof["i"], oof["j"]]}  # fmt: skip


def hdbscan_labels(S: np.ndarray, min_cluster_size: int) -> np.ndarray:
    """HDBSCAN on the distances 1 - S; noise points become single-image scenes."""
    from sklearn.cluster import HDBSCAN

    D = np.clip(1 - S, 0, None)
    # copy=True: with the default (False) HDBSCAN overwrites D in place, so a matrix
    # reused for several sizes would be corrupted after the first fit
    lab = HDBSCAN(min_cluster_size=min_cluster_size, metric="precomputed",
                  copy=True).fit_predict(D)
    noise = lab < 0
    lab[noise] = lab.max() + 1 + np.arange(noise.sum())
    return np.unique(lab, return_inverse=True)[1]


def _hdbscan_grid(S, oof, groups, sizes):
    folds = fold_matrices(oof_with(S, oof), groups)
    preds = [[hdbscan_labels(f["P"], m) for m in sizes] for f in folds]  # [fold][size]
    ari = np.array([[evaluate(f["true"], p)["ari"] for p in row]
                    for f, row in zip(folds, preds)])  # fmt: skip
    return folds, preds, ari


def hdbscan_deploy_size(S: np.ndarray, oof: dict, groups: np.ndarray, sizes=HDBSCAN_SIZES) -> int:
    """min_cluster_size with the best mean ARI over all folds (for a new dataset)."""
    _, _, ari = _hdbscan_grid(S, oof, groups, sizes)
    return int(sizes[int(np.argmax(ari.mean(axis=0)))])


def hdbscan_run(S: np.ndarray, oof: dict, groups: np.ndarray, sizes=HDBSCAN_SIZES) -> dict:
    """HDBSCAN on 1 - S per fold, min_cluster_size chosen on the other folds by ARI."""
    folds, preds, ari = _hdbscan_grid(S, oof, groups, sizes)
    scene, per_fold, offset = np.full(len(groups), -1), [], 0
    for k, f in enumerate(folds):
        m = int(np.argmax(np.delete(ari, k, axis=0).mean(axis=0)))
        pred = preds[k][m]
        per_fold.append({"fold": f["fold"], "min_cluster_size": sizes[m]} | evaluate(f["true"], pred))
        scene[f["images"]] = pred + offset
        offset += pred.max() + 1
    done = scene >= 0
    return {"hdbscan_ari": {"folds": per_fold, "pooled": evaluate(groups[done], scene[done]),
                            "deploy_min_cluster_size": int(sizes[int(np.argmax(ari.mean(axis=0)))]),
                            "scene": scene}}  # fmt: skip


def cmd_embed(dataset: str) -> int:
    import timm
    import torch
    from PIL import Image

    records = load_dataset(dataset)
    model = timm.create_model(DINO, pretrained=True, num_classes=0, img_size=224).eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    out = []
    with torch.no_grad():
        for b in range(0, len(records), 32):
            batch = []
            for r in records[b:b + 32]:
                with Image.open(r.image_path) as im:
                    a = np.asarray(im.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC))
                batch.append(torch.from_numpy(a).permute(2, 0, 1).float() / 255)
            x = (torch.stack(batch) - mean) / std
            out.append(model(x.to(device)).float().cpu().numpy())
            print(f"[embed] {min(b + 32, len(records))}/{len(records)}", flush=True)
    arrays = {"image_id": np.array([r.image_id for r in records]),
              "embedding": np.concatenate(out).astype(np.float32)}  # fmt: skip
    tables.write_arrays(embed_path(dataset), arrays, params={"dataset": dataset, "model": DINO},
                        inputs=[r.image_path for r in records])  # fmt: skip
    print(f"done -> {embed_path(dataset)}", flush=True)
    return 0


def cmd_scenes(name: str) -> int:
    records = load_dataset(DATASET)
    groups = np.array([r.group_id for r in records])
    oof = tables.read_arrays(OOF)
    S = similarity(name)
    if name == "dinov2_hdbscan":
        results = hdbscan_run(S, oof, groups)
        params = {"sizes": list(HDBSCAN_SIZES)}
    else:
        within = S[oof["i"], oof["j"]]
        thresholds = np.quantile(within, QUANTILES)
        results = run(oof_with(S, oof), groups, thresholds=thresholds)
        params = {"quantiles": QUANTILES.tolist()}
    target = SCENES_DIR / f"baseline_{name}_{DATASET}"
    if target.exists():
        print(f"{target} exists; move it away to rerun", file=sys.stderr)
        return 1
    tmp = target.with_name(f".{target.name}.partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    rows = [{"image_id": r.image_id, "sequence_id": r.group_id}
            | {f"scene_{k}": int(v["scene"][n]) for k, v in results.items()}
            for n, r in enumerate(records)]  # fmt: skip
    tables.write(tmp / "scenes.csv", rows, params={"baseline": name} | params, inputs=[OOF])
    metrics = {k: {kk: vv for kk, vv in v.items() if kk != "scene"} for k, v in results.items()}
    (tmp / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    provenance.write(tmp / "provenance.json", {"baseline": name} | params, inputs=[OOF])
    tmp.rename(target)
    for k, v in metrics.items():
        p = v["pooled"]
        print(f"[{name} {k}] ARI {p['ari']:.3f} prec {p['pair_precision']:.3f} "
              f"rec {p['pair_recall']:.3f} scenes {p['scenes']}", flush=True)  # fmt: skip
    return 0


CONFIGS = {  # name -> (scenes.csv, column) at the recall floor (ARI for HDBSCAN)
    "foldlink_image": ("pairwise_cvc-clinicDB_image", "scene_average_recall95"),
    "foldlink_all": ("pairwise_cvc-clinicDB_all", "scene_average_recall95"),
    "histogram": ("baseline_histogram_cvc-clinicDB", "scene_average_recall95"),
    "phash": ("baseline_phash_cvc-clinicDB", "scene_average_recall95"),
    "dinov2": ("baseline_dinov2_cvc-clinicDB", "scene_average_recall95"),
    "dinov2_hdbscan": ("baseline_dinov2_hdbscan_cvc-clinicDB", "scene_hdbscan_ari"),
}


def cmd_compare(replicates: int = 2000, seed: int = 0) -> int:
    """Pair precision and recall of each configuration's scenes, and paired bootstrap
    differences from foldlink (image features), over the 29 sequences."""
    records = load_dataset(DATASET)
    groups = np.array([r.group_id for r in records])
    seqs, seq_of = np.unique(groups, return_inverse=True)
    oof = tables.read_arrays(OOF)
    i, j, y = oof["i"], oof["j"], oof["label"]
    together, inputs = {}, []
    for name, (folder, col) in CONFIGS.items():
        path = SCENES_DIR / folder / "scenes.csv"
        if not path.is_file():
            print(f"skipping {name}: {path} missing", flush=True)
            continue
        inputs.append(path)
        with open(path, newline="") as f:
            scene = {r["image_id"]: int(r[col]) for r in csv.DictReader(f)}
        lab = np.array([scene[r.image_id] for r in records])
        together[name] = lab[i] == lab[j]
    rng = np.random.default_rng(seed)
    point = {n: weighted_pair_scores(y, t, np.ones(len(y))) for n, t in together.items()}
    boot = {n: [] for n in together}
    for _ in range(replicates):
        counts = np.bincount(rng.integers(0, len(seqs), len(seqs)), minlength=len(seqs))
        w = pair_weights(seq_of[i], seq_of[j], counts).astype(float)
        for n, t in together.items():
            boot[n].append(weighted_pair_scores(y, t, w))
    summary, ref = {}, "foldlink_image"
    for n in together:
        b = np.array(boot[n])
        entry = {"precision": point[n][0], "recall": point[n][1],
                 "precision_ci95": np.percentile(b[:, 0], [2.5, 97.5]).tolist(),
                 "recall_ci95": np.percentile(b[:, 1], [2.5, 97.5]).tolist()}  # fmt: skip
        if n != ref and ref in boot:
            d = b - np.array(boot[ref])
            entry |= {"precision_minus_ref_ci95": np.percentile(d[:, 0], [2.5, 97.5]).tolist(),
                      "recall_minus_ref_ci95": np.percentile(d[:, 1], [2.5, 97.5]).tolist()}  # fmt: skip
        summary[n] = entry
        print(f"{n:16s} prec {entry['precision']:.3f} {np.round(entry['precision_ci95'], 3)} "
              f"rec {entry['recall']:.3f} {np.round(entry['recall_ci95'], 3)}", flush=True)  # fmt: skip
    out = Path("data/reports") / f"baselines_{DATASET}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    provenance.write(out / "provenance.json", {"replicates": replicates, "seed": seed}, inputs=inputs)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Unsupervised scene-recovery baselines.")
    sub = ap.add_subparsers(dest="command", required=True)
    e = sub.add_parser("embed")
    e.add_argument("--dataset", default=DATASET)
    s = sub.add_parser("scenes")
    s.add_argument("--name", choices=NAMES, required=True)
    sub.add_parser("compare")
    args = ap.parse_args(argv)
    if args.command == "embed":
        return cmd_embed(args.dataset)
    if args.command == "scenes":
        return cmd_scenes(args.name)
    return cmd_compare()


if __name__ == "__main__":
    sys.exit(main())
