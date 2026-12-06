"""WP6: feature-group ablation report (box-only vs. image-only vs. all features).

Collects the outputs of ``foldlink.model`` and ``foldlink.cluster`` for the three
feature groups and writes, to ``data/reports/ablation_<dataset>/``:

- ``table.md``: pairwise and scene-recovery metrics side by side
- ``pr_curves.png``: out-of-fold precision-recall curves of the three classifiers
- ``summary.json`` and ``provenance.json``

The three runs must already exist:

    uv run python -m foldlink.model --features box     # and image, all
    uv run python -m foldlink.cluster --model data/models/pairwise_<dataset>_box
    uv run python -m foldlink.ablation [--dataset NAME]
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

from foldlink import provenance, tables  # noqa: E402
from foldlink.cluster import SCENES_DIR  # noqa: E402
from foldlink.model import MODELS_DIR  # noqa: E402

REPORTS_DIR = Path("data/reports")
GROUPS = ("box", "image", "all")
LABELS = {"box": "Box only", "image": "Image only", "all": "All features"}
SETTINGS = ("average_ari", "average_recall95")


def collect(dataset: str) -> tuple[dict, list[Path]]:
    """Metrics of every feature group, and the input files they came from."""
    summary, inputs = {}, []
    for group in GROUPS:
        model_dir = MODELS_DIR / f"pairwise_{dataset}_{group}"
        scenes_dir = SCENES_DIR / model_dir.name
        paths = [model_dir / "metrics.json", model_dir / "oof.npz",
                 scenes_dir / "metrics.json"]  # fmt: skip
        missing = [p for p in paths if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"missing run outputs: {missing}")
        inputs += paths
        model = json.loads(paths[0].read_text())
        scenes = json.loads(paths[2].read_text())
        summary[group] = {
            "features": len(model["feature_names"]),
            "pr_auc": model["pooled"]["pr_auc"],
            "roc_auc": model["pooled"]["roc_auc"],
            "fold_pr_auc": [f["pr_auc"] for f in model["folds"]],
            "rounds": [f["rounds"] for f in model["folds"]],
            "scenes": {s: scenes[s]["pooled"] for s in SETTINGS},
            "oof": str(paths[1]),
        }
    return summary, inputs


def table(summary: dict) -> str:
    rows = [
        "| Features | # | PR-AUC | ROC-AUC | Fold PR-AUC | ARI (ARI-opt.) "
        "| Pair recall (ARI-opt.) | ARI (recall ≥ 0.95) | Pair precision (recall ≥ 0.95) "
        "| Pair recall (recall ≥ 0.95) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for group in GROUPS:
        s = summary[group]
        a, r = s["scenes"]["average_ari"], s["scenes"]["average_recall95"]
        folds = f"{min(s['fold_pr_auc']):.2f}–{max(s['fold_pr_auc']):.2f}"
        rows.append(
            f"| {LABELS[group]} | {s['features']} | {s['pr_auc']:.3f} | {s['roc_auc']:.3f} "
            f"| {folds} | {a['ari']:.3f} | {a['pair_recall']:.3f} | {r['ari']:.3f} "
            f"| {r['pair_precision']:.3f} | {r['pair_recall']:.3f} |"
        )
    return "\n".join(rows) + "\n"


def plot(summary: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 4.5), constrained_layout=True)
    prevalence = None
    for group in GROUPS:
        oof = tables.read_arrays(Path(summary[group]["oof"]))
        precision, recall, _ = precision_recall_curve(oof["label"], oof["p"])
        ax.plot(recall, precision,
                label=f"{LABELS[group]} (PR-AUC {summary[group]['pr_auc']:.3f})")  # fmt: skip
        prevalence = float(oof["label"].mean())
    ax.axhline(prevalence, color="grey", linestyle=":", linewidth=1,
               label=f"Chance ({prevalence:.3f})")  # fmt: skip
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02),
           title="Same-scene pair classification (out-of-fold)")  # fmt: skip
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.2), frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Feature-group ablation report.")
    ap.add_argument("--dataset", default="cvc-clinicDB")
    args = ap.parse_args(argv)

    summary, inputs = collect(args.dataset)
    target = REPORTS_DIR / f"ablation_{args.dataset}"
    if target.exists():
        print(f"{target} exists; move it away to rerun", file=sys.stderr)
        return 1
    tmp = target.with_name(f".{target.name}.partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)

    (tmp / "table.md").write_text(table(summary))
    plot(summary, tmp / "pr_curves.png")
    (tmp / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    provenance.write(tmp / "provenance.json", vars(args), inputs=inputs)
    tmp.rename(target)
    print(table(summary), end="", flush=True)
    print(f"done -> {target}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
