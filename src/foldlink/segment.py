"""WP8: how much does split leakage inflate a segmentation benchmark?

A polyp segmentation model is trained with one fixed recipe (``RECIPE``) and evaluated on
CVC-ClinicDB by 5-fold cross-validation under three split types:

- ``random``: images assigned to folds at random (the leaky default)
- ``scene``: folds grouped by the frozen foldlink scenes (no metadata needed)
- ``sequence``: folds grouped by the true sequence ids (the reference)

A model trained on all of ClinicDB is then evaluated once on the held-out CVC-ColonDB
(``external``), after the freeze. Nothing is selected on validation data: the number of
epochs, the learning-rate schedule and the 0.5 threshold are fixed in advance.

Metrics are per image at the native mask resolution (Dice and IoU of the mask binarised at
127, no component filtering; both empty counts as 1) and averaged over images.

    uv sync --extra seg
    uv run python -m foldlink.segment cv --split scene [--smoke]
    uv run python -m foldlink.segment final
    uv run python -m foldlink.segment compare
    uv run python -m foldlink.segment external --dataset cvc-colonDB   # after the freeze

Robustness grid (post-freeze, ClinicDB only): ``cv --arch A --seed S`` trains with the
same recipe but architecture A and seed S (folds stay those of seed 0, so seeds vary the
training only) and also accepts the baseline scene splits ``histogram`` and ``hdbscan``;
outputs go to ``robust/<arch>_s<seed>/``. ``robust-compare`` averages each image over
seeds and bootstraps the optimism over sequences, per architecture.
"""

import argparse
import csv
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import GroupKFold, KFold

from foldlink import provenance
from foldlink.boxes import binarize
from foldlink.data import ImageRecord, load_dataset
from foldlink.infer import require_freeze

SEG_DIR = Path("data/segmentation")
DEV_DATASET = "cvc-clinicDB"
SIZE = (288, 384)  # network input (height, width); ClinicDB's native size
SPLITS = ("random", "scene", "sequence")
FOLDS = 5
SCENES_CSV = Path("data/scenes/pairwise_cvc-clinicDB_image/scenes.csv")
SCENE_COLUMN = "scene_average_recall95"
GROUPED = {  # scene-based split -> (scenes.csv, column)
    "scene": (SCENES_CSV, SCENE_COLUMN),
    "histogram": (Path("data/scenes/baseline_histogram_cvc-clinicDB/scenes.csv"),
                  "scene_average_recall95"),
    "hdbscan": (Path("data/scenes/baseline_dinov2_hdbscan_cvc-clinicDB/scenes.csv"),
                "scene_hdbscan_ari"),
}  # fmt: skip
ROBUST_SPLITS = SPLITS + ("histogram", "hdbscan")
TRANSFER_CSV = Path("data/scenes/transfer_far-polyp-seg/scenes.csv")  # protocol A output
GROUPED_BY_DATASET = {
    DEV_DATASET: GROUPED,
    "far-polyp-seg": {"scene": (TRANSFER_CSV, "scene_foldlink"),
                      "histogram": (TRANSFER_CSV, "scene_histogram"),
                      "hdbscan": (TRANSFER_CSV, "scene_hdbscan")},
}  # fmt: skip
ARCHS = {"unet_r34": ("Unet", "resnet34"), "deeplabv3p_r50": ("DeepLabV3Plus", "resnet50")}
ROBUST_DIR = SEG_DIR / "robust"
RECIPE = {
    "encoder": "resnet34",
    "encoder_weights": "imagenet",
    "epochs": 40,
    "batch_size": 8,
    "lr": 3e-4,
    "weight_decay": 1e-4,
    "schedule": "cosine, no warmup",
    "loss": "BCE + soft Dice",
    "augmentation": "h/v flips, brightness/contrast +-10 %",
    "threshold": 0.5,
    "seed": 0,
}
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
BOOTSTRAP = 2000


# ----------------------------------------------------------------------------- data


def load_images(records: list[ImageRecord], size=SIZE) -> np.ndarray:
    h, w = size
    out = np.empty((len(records), h, w, 3), dtype=np.uint8)
    for k, r in enumerate(records):
        with Image.open(r.image_path) as im:
            out[k] = np.asarray(im.convert("RGB").resize((w, h), Image.Resampling.BILINEAR))
    return out


def load_masks(records: list[ImageRecord], size=SIZE) -> list[np.ndarray] | np.ndarray:
    """Binary masks; resized (nearest) to ``size``, or native size when ``size`` is None."""
    masks = []
    for r in records:
        with Image.open(r.mask_path) as im:
            if size is not None:
                im = im.resize((size[1], size[0]), Image.Resampling.NEAREST)
            masks.append(binarize(np.asarray(im)))
    return np.stack(masks) if size is not None else masks


def dice_iou(pred: np.ndarray, true: np.ndarray) -> tuple[float, float]:
    inter = np.logical_and(pred, true).sum()
    total = pred.sum() + true.sum()
    union = total - inter
    if total == 0:
        return 1.0, 1.0
    return float(2 * inter / total), float(inter / union)


def split_folds(
    records: list[ImageRecord],
    split: str,
    n_folds: int = FOLDS,
    seed: int = 0,
    scenes_csv: Path | None = None,
    grouped: dict = GROUPED,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Folds for a split type. ``sequence`` groups by ``group_id`` (the patient, for
    datasets grouped by patient); scene-based splits read ``grouped[split]``, and
    ``scenes_csv`` overrides the file of the ``scene`` split."""
    n = len(records)
    if split == "random":
        return list(KFold(n_folds, shuffle=True, random_state=seed).split(np.arange(n)))
    if split == "sequence":
        groups = np.array([r.group_id for r in records])
    elif split in grouped:
        path, column = grouped[split]
        path = scenes_csv if split == "scene" and scenes_csv is not None else path
        with open(path, newline="") as f:
            scene = {row["image_id"]: int(row[column]) for row in csv.DictReader(f)}
        groups = np.array([scene[r.image_id] for r in records])
    else:
        raise ValueError(f"unknown split {split!r}")
    return list(GroupKFold(n_folds).split(np.arange(n), groups=groups))


def group_bootstrap(
    values: dict[str, np.ndarray], groups: np.ndarray, replicates=BOOTSTRAP, seed=0
) -> dict[str, np.ndarray]:
    """Means of each value array over resampled groups (paired across arrays)."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    out = {k: np.empty(replicates) for k in values}
    for r in range(replicates):
        w = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))[inv]
        for k, v in values.items():
            out[k][r] = (w * v).sum() / w.sum()
    return out


def interval(samples: np.ndarray) -> list[float]:
    return [float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))]


# ----------------------------------------------------------------------------- torch


def _device():
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model(recipe: dict):
    import segmentation_models_pytorch as smp

    cls = getattr(smp, recipe.get("arch", "Unet"))
    return cls(recipe["encoder"], encoder_weights=recipe["encoder_weights"], classes=1)


def _batch(images, masks, idx, device, gen=None):
    import torch

    x = torch.from_numpy(images[idx]).to(device).permute(0, 3, 1, 2).float() / 255
    y = None if masks is None else torch.from_numpy(masks[idx]).to(device).float()[:, None]
    if gen is not None:  # augmentation, per sample
        b = len(idx)
        flip_h = (torch.rand(b, generator=gen) < 0.5).to(device)
        flip_v = (torch.rand(b, generator=gen) < 0.5).to(device)
        x[flip_h], y[flip_h] = x[flip_h].flip(-1), y[flip_h].flip(-1)
        x[flip_v], y[flip_v] = x[flip_v].flip(-2), y[flip_v].flip(-2)
        contrast = (1 + (torch.rand(b, 1, 1, 1, generator=gen) - 0.5) * 0.2).to(device)
        bright = ((torch.rand(b, 1, 1, 1, generator=gen) - 0.5) * 0.2).to(device)
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        x = ((x - mean) * contrast + mean + bright).clamp(0, 1)
    mean = torch.tensor(MEAN, device=device)[None, :, None, None]
    std = torch.tensor(STD, device=device)[None, :, None, None]
    return (x - mean) / std, y


def train_model(images, masks, idx, recipe, tag, max_steps=None):
    """Train on ``images[idx]`` for the fixed number of epochs; one log line per step."""
    import torch

    device = _device()
    torch.manual_seed(recipe["seed"])
    rng = np.random.default_rng(recipe["seed"])
    gen = torch.Generator().manual_seed(recipe["seed"])
    model = build_model(recipe).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=recipe["lr"],
                            weight_decay=recipe["weight_decay"])  # fmt: skip
    bs = recipe["batch_size"]
    per_epoch = len(idx) // bs if len(idx) % bs < 2 else math.ceil(len(idx) / bs)
    total = recipe["epochs"] * per_epoch if max_steps is None else max_steps
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total) / total))
    )
    bce = torch.nn.BCEWithLogitsLoss()
    use_amp = device.type == "cuda"
    model.train()
    step, start = 0, time.monotonic()
    for epoch in range(recipe["epochs"]):
        order = rng.permutation(idx)
        for b in range(per_epoch):
            batch = np.sort(order[b * bs:(b + 1) * bs])
            x, y = _batch(images, masks, batch, device, gen)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = model(x)
            logits = logits.float()
            prob = torch.sigmoid(logits)
            inter = (prob * y).sum(dim=(1, 2, 3))
            soft_dice = 1 - (2 * inter + 1) / (prob.sum(dim=(1, 2, 3)) + y.sum(dim=(1, 2, 3)) + 1)
            loss = bce(logits, y) + soft_dice.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            speed = step / (time.monotonic() - start)
            print(f"[{tag}] epoch {epoch + 1}/{recipe['epochs']} step {step}/{total} "
                  f"loss {loss.item():.4f} lr {sched.get_last_lr()[0]:.2e} "
                  f"{speed:.1f} it/s eta {(total - step) / speed:.0f}s", flush=True)  # fmt: skip
            if step >= total:
                return model
    return model


def predict(model, images, idx, batch_size=16) -> np.ndarray:
    import torch

    device = _device()
    model.eval()
    out = []
    with torch.no_grad():
        for b in range(0, len(idx), batch_size):
            x, _ = _batch(images, None, np.asarray(idx[b:b + batch_size]), device)
            with torch.autocast(device.type, dtype=torch.bfloat16,
                                enabled=device.type == "cuda"):  # fmt: skip
                p = torch.sigmoid(model(x).float())
            out.append(p[:, 0].cpu().numpy())
    return np.concatenate(out)


def resize_prob(prob: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Bilinear resize of a probability map to the native mask ``shape``."""
    if prob.shape == shape:
        return prob
    im = Image.fromarray(prob.astype(np.float32), mode="F")
    return np.asarray(im.resize((shape[1], shape[0]), Image.Resampling.BILINEAR))


# ----------------------------------------------------------------------------- commands


def _target(name: str) -> tuple[Path, Path]:
    target = SEG_DIR / name
    if target.exists():
        raise FileExistsError(f"{target} exists; move it away to rerun")
    tmp = target.with_name(f".{target.name}.partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    return target, tmp


def _write_rows(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _robust_dir(dataset: str) -> Path:
    return ROBUST_DIR if dataset == DEV_DATASET else SEG_DIR / f"robust_{dataset}"


def cmd_cv(split: str, smoke: bool, arch: str = "unet_r34", seed: int | None = None,
           dataset: str = DEV_DATASET) -> int:
    recipe = RECIPE | ({"epochs": 1} if smoke else {})
    name = f"{'smoke_' if smoke else ''}cv_{split}"
    if seed is None and dataset != DEV_DATASET:
        raise ValueError("other datasets run only in the robustness grid (give a seed)")
    if seed is not None:  # robustness grid
        cls, encoder = ARCHS[arch]
        recipe |= {"arch": cls, "encoder": encoder, "seed": seed}
        name = f"{_robust_dir(dataset).relative_to(SEG_DIR)}/{arch}_s{seed}/{name}"
    grouped = GROUPED_BY_DATASET[dataset]
    records = load_dataset(dataset)  # refuses a held-out set before its freeze
    images, masks = load_images(records), load_masks(records)
    native = load_masks(records, size=None)  # scored at native resolution
    folds = split_folds(records, split, seed=RECIPE["seed"],
                        grouped=grouped)  # same folds for every seed
    target, tmp = _target(name)
    rows, per_fold = [], []
    for k, (trn, val) in enumerate(folds[:1] if smoke else folds):
        model = train_model(images, masks, trn, recipe, f"{split} fold {k}",
                            max_steps=20 if smoke else None)  # fmt: skip
        prob = predict(model, images, val)
        scores = [dice_iou(resize_prob(p, native[i].shape) >= recipe["threshold"], native[i])
                  for p, i in zip(prob, val)]  # fmt: skip
        for i, (d, j) in zip(val, scores):
            rows.append({"image_id": records[i].image_id, "sequence_id": records[i].group_id,
                         "fold": k, "dice": d, "iou": j})  # fmt: skip
        per_fold.append({"fold": k, "images": len(val), "train_images": len(trn),
                         "dice": float(np.mean([s[0] for s in scores])),
                         "iou": float(np.mean([s[1] for s in scores]))})  # fmt: skip
        print(f"[{split} fold {k}] Dice {per_fold[-1]['dice']:.4f} "
              f"IoU {per_fold[-1]['iou']:.4f}", flush=True)  # fmt: skip
    metrics = {"split": split, "smoke": smoke, "recipe": recipe, "folds": per_fold,
               "dice": float(np.mean([r["dice"] for r in rows])),
               "iou": float(np.mean([r["iou"] for r in rows]))}  # fmt: skip
    _write_rows(tmp / "per_image.csv", rows)
    (tmp / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    scenes = [grouped[split][0]] if split in grouped else []  # only splits that read scenes
    provenance.write(tmp / "provenance.json", {"command": "cv", "split": split, "arch": arch,
                     "dataset": dataset,
                     "smoke": smoke, "recipe": recipe}, inputs=scenes)  # fmt: skip
    tmp.rename(target)
    print(f"done: {split} Dice {metrics['dice']:.4f} IoU {metrics['iou']:.4f} -> {target}",
          flush=True)  # fmt: skip
    return 0


def cmd_final(smoke: bool) -> int:
    import torch

    recipe = RECIPE | ({"epochs": 1} if smoke else {})
    records = load_dataset(DEV_DATASET)
    images, masks = load_images(records), load_masks(records)
    target, tmp = _target("smoke_final" if smoke else "final")
    model = train_model(images, masks, np.arange(len(records)), recipe, "final",
                        max_steps=5 if smoke else None)  # fmt: skip
    torch.save(model.state_dict(), tmp / "model.pt")
    provenance.write(tmp / "provenance.json", {"command": "final", "smoke": smoke,
                     "recipe": recipe})  # fmt: skip
    tmp.rename(target)
    print(f"done: final model -> {target}", flush=True)
    return 0


def cmd_compare() -> int:
    """Optimism of each split type relative to the sequence-grouped reference, with a
    bootstrap over sequences (paired: the same images under every split)."""
    per = {}
    for split in SPLITS:
        with open(SEG_DIR / f"cv_{split}" / "per_image.csv", newline="") as f:
            per[split] = {r["image_id"]: r for r in csv.DictReader(f)}
    ids = sorted(per["sequence"], key=int)
    groups = np.array([int(per["sequence"][i]["sequence_id"]) for i in ids])
    values = {f"{m}_{s}": np.array([float(per[s][i][m]) for i in ids])
              for m in ("dice", "iou") for s in SPLITS}  # fmt: skip
    for m in ("dice", "iou"):
        for s in ("random", "scene"):
            values[f"{m}_{s}_minus_sequence"] = values[f"{m}_{s}"] - values[f"{m}_sequence"]
    boot = group_bootstrap(values, groups)
    summary = {k: {"estimate": float(v.mean()), "ci95": interval(boot[k])}
               for k, v in values.items()}  # fmt: skip
    target, tmp = _target("compare")
    (tmp / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    provenance.write(tmp / "provenance.json", {"command": "compare"},
                     inputs=[SEG_DIR / f"cv_{s}" / "per_image.csv" for s in SPLITS])  # fmt: skip
    tmp.rename(target)
    for k, v in summary.items():
        print(f"{k:28s} {v['estimate']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]")
    return 0


def _read_per_image(path: Path) -> dict[str, dict]:
    with open(path, newline="") as f:
        return {r["image_id"]: r for r in csv.DictReader(f)}


def cmd_robust_compare(dataset: str = DEV_DATASET) -> int:
    """Per architecture: each image's score averaged over the seeds that completed every
    split, the optimism of each split relative to the sequence split, and 95 % intervals
    from a bootstrap over sequences (paired). Per-seed means show the spread over seeds."""
    summary, inputs = {}, []
    for arch in ARCHS:
        per: dict[str, dict[int, dict]] = {s: {} for s in ROBUST_SPLITS}
        for run in sorted(_robust_dir(dataset).glob(f"{arch}_s*")):
            seed = int(run.name.rsplit("_s", 1)[1])
            for split in ROBUST_SPLITS:
                path = run / f"cv_{split}" / "per_image.csv"
                if path.is_file():
                    per[split][seed] = _read_per_image(path)
                    inputs.append(path)
        seeds = sorted(set.intersection(*(set(v) for v in per.values())))
        if not seeds:
            print(f"{arch}: no seed has all splits yet", flush=True)
            continue
        ref = per["sequence"][seeds[0]]
        ids = sorted(ref, key=int)
        groups = np.array([int(ref[i]["sequence_id"]) for i in ids])

        def score(split, seed, m):
            return np.array([float(per[split][seed][i][m]) for i in ids])

        values = {f"{m}_{s}": np.mean([score(s, k, m) for k in seeds], axis=0)
                  for m in ("dice", "iou") for s in ROBUST_SPLITS}  # fmt: skip
        for m in ("dice", "iou"):
            for s in ROBUST_SPLITS:
                if s != "sequence":
                    values[f"{m}_{s}_minus_sequence"] = values[f"{m}_{s}"] - values[f"{m}_sequence"]
        boot = group_bootstrap(values, groups)
        entry = {k: {"estimate": float(v.mean()), "ci95": interval(boot[k])}
                 for k, v in values.items()}  # fmt: skip
        entry["seeds"] = seeds
        entry["per_seed_dice"] = {s: {str(k): float(score(s, k, "dice").mean()) for k in seeds}
                                  for s in ROBUST_SPLITS}  # fmt: skip
        summary[arch] = entry
        print(f"== {arch} (seeds {seeds})", flush=True)
        for s in ROBUST_SPLITS:
            k = f"dice_{s}" if s == "sequence" else f"dice_{s}_minus_sequence"
            v = entry[k]
            print(f"  {k:28s} {v['estimate']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]  "
                  f"per seed {entry['per_seed_dice'][s]}", flush=True)  # fmt: skip
    if not summary:
        print("nothing to compare", file=sys.stderr)
        return 1
    target, tmp = _target(f"{_robust_dir(dataset).relative_to(SEG_DIR)}/compare")
    (tmp / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    provenance.write(tmp / "provenance.json", {"command": "robust-compare", "dataset": dataset},
                     inputs=inputs)  # fmt: skip
    tmp.rename(target)
    return 0


def cmd_external(dataset: str, model_path: Path = SEG_DIR / "final" / "model.pt") -> int:
    import torch

    require_freeze(dataset)
    records = load_dataset(dataset)
    grouped = all(r.group_id is not None for r in records)  # e.g. patients (freeze-2)
    scenes_csv = Path(f"data/scenes/frozen_{dataset}/scenes.csv")
    scene_rows = {}
    if not grouped:  # no groups: bootstrap over frozen scenes, duplicate rule applies
        with open(scenes_csv, newline="") as f:
            scene_rows = {r["image_id"]: r for r in csv.DictReader(f)}
    model = build_model(RECIPE | {"encoder_weights": None}).to(_device())
    model.load_state_dict(torch.load(model_path, map_location=_device()))
    images = load_images(records)
    native = load_masks(records, size=None)
    prob = predict(model, images, np.arange(len(records)))
    rows = []
    for k, r in enumerate(records):
        pred = resize_prob(prob[k], native[k].shape) >= RECIPE["threshold"]
        d, j = dice_iou(pred, native[k])
        if grouped:
            rows.append({"image_id": r.image_id, "scene_id": int(r.group_id),
                         "cross_duplicate": 0, "dice": d, "iou": j})  # fmt: skip
            continue
        s = scene_rows[r.image_id]
        rows.append({"image_id": r.image_id, "scene_id": int(s["scene_id"]),
                     "cross_duplicate": int(s["cross_duplicate"]), "dice": d, "iou": j})  # fmt: skip
    summary = {}
    analyses = [("all_images", lambda r: True)] if grouped else [
        ("primary_excluding_cross_duplicates", lambda r: r["cross_duplicate"] == 0),
        ("all_images", lambda r: True)]  # fmt: skip
    for name, keep in analyses:
        sel = [r for r in rows if keep(r)]
        if not sel:  # e.g. every image flagged as a cross-dataset duplicate
            summary[name] = {"images": 0, "dice": None, "iou": None}
            continue
        vals = {m: np.array([r[m] for r in sel]) for m in ("dice", "iou")}
        boot = group_bootstrap(vals, np.array([r["scene_id"] for r in sel]))
        summary[name] = {"images": len(sel)} | {
            m: {"estimate": float(v.mean()), "ci95": interval(boot[m])} for m, v in vals.items()
        }  # fmt: skip
    target, tmp = _target(f"external_{dataset}")
    _write_rows(tmp / "per_image.csv", rows)
    (tmp / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    provenance.write(tmp / "provenance.json", {"command": "external", "dataset": dataset,
                     "recipe": RECIPE, "bootstrap_over": "group_id" if grouped else "frozen scenes"},
                     inputs=[model_path] + ([] if grouped else [scenes_csv]))  # fmt: skip
    tmp.rename(target)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="WP8 segmentation leakage experiment.")
    sub = ap.add_subparsers(dest="command", required=True)
    cv = sub.add_parser("cv")
    cv.add_argument("--split", choices=ROBUST_SPLITS, required=True)
    cv.add_argument("--smoke", action="store_true")
    cv.add_argument("--arch", choices=list(ARCHS), default="unet_r34")
    cv.add_argument("--seed", type=int, help="robustness grid: write to robust/<arch>_s<seed>")
    cv.add_argument("--dataset", default=DEV_DATASET, choices=list(GROUPED_BY_DATASET))
    final = sub.add_parser("final")
    final.add_argument("--smoke", action="store_true")
    sub.add_parser("compare")
    rc = sub.add_parser("robust-compare")
    rc.add_argument("--dataset", default=DEV_DATASET, choices=list(GROUPED_BY_DATASET))
    ext = sub.add_parser("external")
    ext.add_argument("--dataset", required=True)
    ext.add_argument("--model", type=Path, default=SEG_DIR / "final" / "model.pt")
    args = ap.parse_args(argv)
    if args.command == "cv":
        if args.split not in SPLITS and args.seed is None:
            ap.error(f"--split {args.split} needs --seed (robustness grid)")
        return cmd_cv(args.split, args.smoke, args.arch, args.seed, args.dataset)
    if args.command == "robust-compare":
        return cmd_robust_compare(args.dataset)
    if args.command == "final":
        return cmd_final(args.smoke)
    if args.command == "compare":
        return cmd_compare()
    return cmd_external(args.dataset, args.model)


if __name__ == "__main__":
    sys.exit(main())
