"""Figures for the paper, from the result files (run from the repository root):

    uv run python scripts/make_figures.py [--out paper/figures]

- leakage.pdf: optimism of each cross-validation split (mean Dice minus that of the
  reference split, averaged over seeds) on CVC-ClinicDB and, once its comparison
  exists, FAR-POLYP-SEG, from data/segmentation/robust*/compare/summary.json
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


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT, help="output folder")
    ap.add_argument("--pr-curves", action="store_true", help="also draw pr_curves.pdf")
    args = ap.parse_args()
    leakage_grid(args.out / "leakage.pdf")
    if args.pr_curves:
        pr_curves(args.out / "pr_curves.pdf")
    print(f"figures written to {args.out}")
