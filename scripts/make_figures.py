"""Figures for the paper, from the result files (run from the repository root):

    uv run python scripts/make_figures.py [--out paper/figures]

- leakage.pdf: optimism of each cross-validation split (mean Dice minus that of the
  reference split, averaged over seeds) on CVC-ClinicDB and, once its comparison
  exists, FAR-POLYP-SEG, from data/segmentation/robust*/compare/summary.json
- sweep.pdf: optimism against the share of same-sequence pairs kept together, for the
  scenes clustered over all of CVC-ClinicDB (post hoc), from
  data/segmentation/posthoc/compare/summary.json
- pairs.pdf: example image pairs: ClinicDB frames of one sequence on the two sides of the
  random split, and the ColonDB images that the frozen classifier scored highest against
  ClinicDB (data/scenes/frozen_cvc-colonDB/scenes.csv). It embeds dataset frames.
- pr_curves.pdf (--pr-curves): precision-recall curves of the pairwise classifiers
  (not in the current paper)

Palette: categorical slots 1-3 of the dataviz reference palette (validated for all
pairs, light mode); orange and aqua are below 3:1 contrast, so every curve is also
labelled directly.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

OUT = Path("paper/figures")  # the paper repository, checked out inside this one
INK, INK_2, RULE = "#191919", "#666666", "#d9d9d9"
SERIES = {"box": "#257de0", "image": "#f47230", "all": "#00b894"}
NAMES = {"box": "Box features", "image": "Image features", "all": "All features"}
plt.rcParams.update({
    "font.size": 9, "axes.labelcolor": INK, "text.color": INK, "axes.edgecolor": INK_2,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.linewidth": 0.8, "pdf.fonttype": 42,
})  # fmt: skip


def pr_curves(out: Path = OUT / "pr_curves.pdf") -> None:
    fig, ax = plt.subplots(figsize=(4.6, 3.6), constrained_layout=True)
    curves, prevalence = {}, None
    summary = json.loads(Path("data/reports/ablation_cvc-clinicDB/summary.json").read_text())
    for group in ("box", "image", "all"):
        oof = np.load(f"data/models/pairwise_cvc-clinicDB_{group}/oof.npz")
        precision, recall, _ = precision_recall_curve(oof["label"], oof["p"])
        curves[group] = (recall, precision)
        ax.plot(recall, precision, color=SERIES[group], linewidth=1.6, label=NAMES[group])
        prevalence = float(oof["label"].mean())

    def at(group, r):
        recall, precision = curves[group]
        order = np.argsort(recall)
        return float(np.interp(r, recall[order], precision[order]))

    spots = {"all": (0.60, (0.66, 0.96)), "image": (0.88, (0.78, 0.72)),
             "box": (0.30, (0.06, 0.40))}  # fmt: skip
    for group, (r, xy) in spots.items():
        ax.annotate(f"{NAMES[group]} ({summary[group]['pr_auc']:.3f})", xy=(r, at(group, r)),
                    xytext=xy, fontsize=8,
                    arrowprops={"arrowstyle": "-", "color": INK_2, "linewidth": 0.7})  # fmt: skip
    ax.axhline(prevalence, color=INK_2, linewidth=0.8)
    ax.text(0.22, prevalence + 0.015, f"No information ({prevalence:.3f})", fontsize=7.5,
            color=INK_2)  # fmt: skip
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.03))
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=3, frameon=False,
              fontsize=7.5, borderaxespad=0, handlelength=1.5)  # fmt: skip
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=RULE, linewidth=0.5)
    ax.set_axisbelow(True)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


ARCH = {"unet_r34": ("U-Net", SERIES["box"]), "deeplabv3p_r50": ("DeepLabV3+", SERIES["image"])}
SPLITS = [("random", "Random"), ("hdbscan", "HDBSCAN scenes"),
          ("histogram", "Histogram scenes"), ("scene", "foldlink scenes")]  # fmt: skip


def leakage_grid(out: Path = OUT / "leakage.pdf") -> None:
    """Optimism (split minus reference Dice, mean over seeds) per dataset and architecture."""
    panels = [("CVC-ClinicDB (vs. sequences)", Path("data/segmentation/robust/compare/summary.json")),
              ("FAR-POLYP-SEG (vs. patients)",
               Path("data/segmentation/robust_far-polyp-seg/compare/summary.json"))]  # fmt: skip
    panels = [(t, json.loads(p.read_text())) for t, p in panels if p.is_file()]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.3 * len(panels) + 0.9, 2.5),
                             sharey=True, constrained_layout=True, squeeze=False)  # fmt: skip
    for ax, (title, summary) in zip(axes[0], panels):
        for a, (arch, (name, colour)) in enumerate(ARCH.items()):
            if arch not in summary:
                continue
            for k, (split, _) in enumerate(SPLITS):
                e = summary[arch][f"dice_{split}_minus_sequence"]
                y = len(SPLITS) - 1 - k + (0.14 if a == 0 else -0.14)
                lo, hi = e["ci95"]
                ax.plot([lo, hi], [y, y], color=colour, linewidth=1.8, solid_capstyle="round")
                ax.plot(e["estimate"], y, "o", markersize=5, color=colour,
                        label=name if k == 0 else None)  # fmt: skip
        ax.axvline(0, color=INK_2, linewidth=0.8)
        ax.set_title(title, fontsize=8.5, color=INK)
        ax.set_xlabel("Optimism in mean Dice (95% interval)")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color=RULE, linewidth=0.5)
        ax.set_axisbelow(True)
    axes[0][0].set_yticks(range(len(SPLITS)), [s[1] for s in SPLITS][::-1])
    axes[0][0].set_ylim(-0.6, len(SPLITS) - 0.4)
    axes[0][0].legend(loc="lower right", frameon=False, fontsize=7.5, handlelength=1)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def sweep(out: Path = OUT / "sweep.pdf") -> None:
    """Optimism against pair recall for the whole-dataset scenes (post hoc), one panel
    per architecture that has the recall sweep."""
    summary = json.loads(Path("data/segmentation/posthoc/compare/summary.json").read_text())
    archs = [a for a in ARCH if a in summary and "foldlink_r50" in summary[a]["splits"]]
    fig, axes = plt.subplots(1, len(archs), figsize=(3.4 * len(archs) + 0.6, 3.1), sharey=True,
                             constrained_layout=True, squeeze=False)  # fmt: skip
    series = [("foldlink", "foldlink", SERIES["box"], "o"),
              ("histogram", "Histogram", SERIES["image"], "s")]  # fmt: skip
    for ax, arch in zip(axes[0], archs):
        splits = summary[arch]["splits"]
        ax.axhspan(-summary["margin"], summary["margin"], color=RULE, alpha=0.45, linewidth=0)
        ax.axhline(0, color=INK_2, linewidth=0.8)
        for prefix, name, colour, marker in series:
            rows = sorted((v["pair_recall"], v["optimism"], v["ci95"])
                          for k, v in splits.items() if k.startswith(prefix))  # fmt: skip
            ax.plot([r[0] for r in rows], [r[1] for r in rows], color=colour, linewidth=1.2,
                    marker=marker, markersize=4.5, label=name)  # fmt: skip
            for r, _, (lo, hi) in rows:
                ax.plot([r, r], [lo, hi], color=colour, linewidth=1.4, solid_capstyle="round")
        for key in ("hdbscan_frozen", "hdbscan_attached"):
            if key in splits:
                v = splits[key]
                ax.plot([v["pair_recall"]] * 2, v["ci95"], color=SERIES["all"], linewidth=1.4,
                        solid_capstyle="round")  # fmt: skip
                ax.plot(v["pair_recall"], v["optimism"], "D", markersize=4.5,
                        color=SERIES["all"],
                        label="HDBSCAN" if key == "hdbscan_frozen" else None)  # fmt: skip
                if key == "hdbscan_attached":  # the legend names the other
                    ax.annotate("attached", (v["pair_recall"], v["ci95"][1]), xytext=(0, 3),
                                textcoords="offset points", ha="center", fontsize=7,
                                color=INK_2)  # fmt: skip
        ax.set_title(ARCH[arch][0], fontsize=8.5, color=INK)
        ax.set(xlabel="Same-sequence pairs kept together", xlim=(0.4, 1.0))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color=RULE, linewidth=0.5)
        ax.set_axisbelow(True)
    axes[0][0].text(0.405, summary["margin"] - 0.004, "equivalence margin", fontsize=7,
                    color=INK_2, va="top")  # fmt: skip
    axes[0][0].set_ylabel("Optimism in mean Dice (95% interval)")
    axes[0][0].legend(loc="lower left", frameon=False, fontsize=7.5, handlelength=1.6)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def pairs(out: Path = OUT / "pairs.pdf") -> None:
    """Top: for two sequences, the test image of the registered random split and the
    training image of its sequence that is most alike (histogram similarity). Bottom:
    the ColonDB images with the highest frozen probability against ClinicDB, one per
    ClinicDB image, each with that image."""
    import csv

    from PIL import Image

    from foldlink.baselines import similarity
    from foldlink.data import load_dataset
    from foldlink.posthoc import image_folds

    records = load_dataset("cvc-clinicDB")
    by_id = {r.image_id: r for r in records}
    seq = np.array([r.group_id for r in records])
    fold = image_folds(records, "random")
    S = similarity("histogram")
    crossing = (seq[:, None] == seq[None]) & (fold[:, None] != fold[None])
    best = np.where(crossing, S, -1)
    top, used = [], set()
    for i in np.argsort(best.max(axis=1))[::-1]:
        if seq[i] not in used:
            used.add(seq[i])
            j = int(np.argmax(best[i]))
            top.append((records[i].image_path, records[j].image_path,
                        f"sequence {seq[i]}: frames {records[i].image_id} and "
                        f"{records[j].image_id}"))  # fmt: skip
        if len(top) == 2:
            break
    with open("data/scenes/frozen_cvc-colonDB/scenes.csv", newline="") as f:
        ranked = sorted(csv.DictReader(f), key=lambda r: -float(r["max_p_reference"]))
    rows = []
    for r in ranked:  # highest first, one per ClinicDB image
        if r["nearest_reference_id"] not in {x["nearest_reference_id"] for x in rows}:
            rows.append(r)
        if len(rows) == 2:
            break
    colon = Path("data/cvc-colonDB/CVC-ColonDB/images")
    bottom = [(colon / f"{r['image_id']}.png", by_id[r["nearest_reference_id"]].image_path,
               f"ColonDB {r['image_id']} and ClinicDB {r['nearest_reference_id']}: "
               f"p = {float(r['max_p_reference']):.2f}") for r in rows]  # fmt: skip
    fig, axes = plt.subplots(2, 4, figsize=(6.6, 3.1), constrained_layout=True)
    for row, pairs_ in zip(axes, (top, bottom)):
        for k, (a, b, title) in enumerate(pairs_):
            for ax, path in zip(row[2 * k:2 * k + 2], (a, b)):
                with Image.open(path) as im:
                    ax.imshow(im.convert("RGB").resize((384, 288)))
                ax.set_axis_off()
            row[2 * k].set_title(title, fontsize=7, color=INK, loc="left")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT, help="output folder")
    ap.add_argument("--pr-curves", action="store_true", help="also draw pr_curves.pdf")
    ap.add_argument("--pairs", action="store_true",
                    help="also draw pairs.pdf (embeds dataset frames)")
    args = ap.parse_args()
    leakage_grid(args.out / "leakage.pdf")
    if Path("data/segmentation/posthoc/compare/summary.json").is_file():
        sweep(args.out / "sweep.pdf")
    if args.pairs:
        pairs(args.out / "pairs.pdf")
    if args.pr_curves:
        pr_curves(args.out / "pr_curves.pdf")
    print(f"figures written to {args.out}")
