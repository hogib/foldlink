"""Build the foldlink presentation (16:9 PDF) from the run outputs.

    uv run --with reportlab python slides/build_slides.py

Reads data/reports, data/models and data/cvc-clinicDB; writes slides/build/*.png and
slides/foldlink_slides.pdf. Charts use DejaVu Sans (bundled with matplotlib), which the
slides also use, so text matches and every glyph (−, ≥, →, Δ) renders.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from reportlab.lib.colors import HexColor  # noqa: E402
from reportlab.lib.styles import ParagraphStyle  # noqa: E402
from reportlab.pdfbase import pdfmetrics  # noqa: E402
from reportlab.pdfbase.ttfonts import TTFont  # noqa: E402
from reportlab.lib.fonts import addMapping  # noqa: E402
from reportlab.pdfgen import canvas  # noqa: E402
from reportlab.platypus import Paragraph, Table, TableStyle  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "slides"
BUILD = OUT_DIR / "build"
REPORTS = ROOT / "data/reports"
MODELS = ROOT / "data/models"
FRAMES = ROOT / "data/cvc-clinicDB/PNG/Original"

# Palette: dataviz reference palette, categorical slots 1-3 (validated all-pairs, light).
INK = "#191919"
INK_2 = "#666666"
RULE = "#d9d9d9"
SURFACE_2 = "#f4f6f9"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
SERIES = {"box": BLUE, "image": ORANGE, "all": AQUA}
NAMES = {"box": "Box only", "image": "Image only", "all": "All features"}

W, H = 960, 540
MARGIN = 54

FONT_DIR = Path(matplotlib.get_data_path()) / "fonts/ttf"
pdfmetrics.registerFont(TTFont("DejaVu", str(FONT_DIR / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DejaVu-Bold", str(FONT_DIR / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("DejaVu-Oblique", str(FONT_DIR / "DejaVuSans-Oblique.ttf")))
addMapping("DejaVu", 0, 0, "DejaVu")
addMapping("DejaVu", 1, 0, "DejaVu-Bold")
addMapping("DejaVu", 0, 1, "DejaVu-Oblique")
addMapping("DejaVu", 1, 1, "DejaVu-Bold")

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
    "axes.labelcolor": INK, "axes.edgecolor": INK_2, "xtick.color": INK_2,
    "ytick.color": INK_2, "axes.linewidth": 0.8,
})  # fmt: skip


# ----------------------------------------------------------------------------- charts


def save_rgb(fig, path: Path) -> None:
    """Save as flat RGB: an alpha channel renders as a faint box on some viewers."""
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    with Image.open(path) as im:
        rgb = im.convert("RGB")
    rgb.save(path)


def chart_pr_curves(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.6, 4.3), constrained_layout=True)
    curves = {}
    for group in ("box", "image", "all"):
        oof = np.load(MODELS / f"pairwise_cvc-clinicDB_{group}" / "oof.npz")
        precision, recall, _ = precision_recall_curve(oof["label"], oof["p"])
        curves[group] = (recall, precision)
        ax.plot(recall, precision, color=SERIES[group], linewidth=2, label=NAMES[group])
        prevalence = float(oof["label"].mean())
    summary = json.loads((REPORTS / "ablation_cvc-clinicDB/summary.json").read_text())

    def at(group, r):
        recall, precision = curves[group]
        order = np.argsort(recall)
        return float(np.interp(r, recall[order], precision[order]))

    # Direct labels in text ink with thin leaders (orange and aqua are below 3:1).
    spots = {"all": (0.60, (0.70, 0.95)), "image": (0.88, (0.82, 0.70)),
             "box": (0.30, (0.08, 0.40))}  # fmt: skip
    for group, (r, (tx, ty)) in spots.items():
        ax.annotate(f"{NAMES[group]}  {summary[group]['pr_auc']:.3f}", xy=(r, at(group, r)),
                    xytext=(tx, ty), fontsize=10, color=INK,
                    arrowprops={"arrowstyle": "-", "color": INK_2, "linewidth": 0.8})  # fmt: skip
    ax.axhline(prevalence, color=INK_2, linewidth=1)
    ax.text(0.25, prevalence + 0.015, f"Chance {prevalence:.3f}", fontsize=9, color=INK_2)
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.03))
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=3, frameon=False,
              fontsize=9, borderaxespad=0, handlelength=1.6)  # fmt: skip
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=RULE, linewidth=0.6)
    ax.set_axisbelow(True)
    save_rgb(fig, path)


def chart_leakage(path: Path) -> None:
    seg = ROOT / "data/segmentation"
    cmp_ = json.loads((seg / "compare/summary.json").read_text())
    ext = json.loads((seg / "external_cvc-colonDB/summary.json").read_text())["all_images"]
    rows = [
        ("Random split (CV)", cmp_["dice_random"]),
        ("foldlink scene split (CV)", cmp_["dice_scene"]),
        ("True-sequence split (CV)", cmp_["dice_sequence"]),
        ("Held-out CVC-ColonDB", ext["dice"]),
    ]
    fig, ax = plt.subplots(figsize=(6.8, 3.3), constrained_layout=True)
    for k, (label, e) in enumerate(rows):
        y = len(rows) - 1 - k
        lo, hi = e["ci95"]
        ax.plot([lo, hi], [y, y], color=BLUE, linewidth=2, solid_capstyle="round")
        ax.plot(e["estimate"], y, "o", markersize=8, color=BLUE)
        ax.text(1.005, y, f"{e['estimate']:.3f}  [{lo:.3f}, {hi:.3f}]", va="center",
                fontsize=9, color=INK)  # fmt: skip
    ax.axhline(0.5, color=RULE, linewidth=1)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1], fontsize=10)
    ax.set_xlim(0.55, 1.18)
    ax.set_xticks([0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_xlabel("Mean Dice, 95 % bootstrap interval")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=RULE, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    save_rgb(fig, path)


def chart_forest(path: Path) -> None:
    s = json.loads((REPORTS / "bootstrap_cvc-clinicDB/summary.json").read_text())
    rows = [
        ("pr_auc_image_minus_box", "PR-AUC: image only − box only"),
        ("pr_auc_all_minus_box", "PR-AUC: all features − box only"),
        ("pr_auc_all_minus_image", "PR-AUC: all features − image only"),
        ("pr_auc_all_minus_hist_bhattacharyya", "PR-AUC: all features − best single feature"),
        ("scene_precision_image_minus_all", "Scene precision at recall floor:\nimage only − all features"),
    ]  # fmt: skip
    fig, ax = plt.subplots(figsize=(6.8, 3.6), constrained_layout=True)
    for k, (key, label) in enumerate(rows):
        y = len(rows) - 1 - k
        est, (lo, hi) = s[key]["estimate"], s[key]["ci95"]
        established = lo > 0 or hi < 0
        ax.plot([lo, hi], [y, y], color=BLUE, linewidth=2, solid_capstyle="round")
        ax.plot(est, y, "o", markersize=8, color=BLUE,
                markerfacecolor=BLUE if established else "white", markeredgewidth=2)  # fmt: skip
        text = f"{est:+.3f}  [{lo:+.3f}, {hi:+.3f}]".replace("-", "−")
        ax.text(0.46, y, text, va="center", fontsize=9, color=INK)
    ax.axvline(0, color=INK_2, linewidth=1)
    ax.set_yticks(range(len(rows)), [r[1] for r in rows][::-1], fontsize=9)
    ax.set_xlim(-0.1, 0.80)
    ax.set_xticks([-0.1, 0, 0.1, 0.2, 0.3, 0.4])
    ax.set_xlabel("Difference, 95 % sequence-bootstrap interval")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=RULE, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    save_rgb(fig, path)


# ----------------------------------------------------------------------------- slides


def style(size=15, color=INK, leading=None, bold=False, **kw) -> ParagraphStyle:
    return ParagraphStyle(
        "s", fontName="DejaVu-Bold" if bold else "DejaVu", fontSize=size,
        leading=leading or size * 1.35, textColor=HexColor(color), **kw,
    )  # fmt: skip


def para(c, text, x, y_top, width, st) -> float:
    """Draw a paragraph with its top at ``y_top``; return its height."""
    p = Paragraph(text, st)
    _, h = p.wrap(width, H)
    p.drawOn(c, x, y_top - h)
    return h


def bullets(c, items, x, y_top, width, size=15, gap=9) -> float:
    st = style(size, leftIndent=16, bulletIndent=0, bulletFontName="DejaVu")
    y = y_top
    for item in items:
        p = Paragraph(item, st, bulletText="•")
        _, h = p.wrap(width, H)
        p.drawOn(c, x, y - h)
        y -= h + gap
    return y_top - y


class Deck:
    def __init__(self, path: Path):
        self.c = canvas.Canvas(str(path), pagesize=(W, H))
        self.c.setTitle("foldlink: leakage-aware grouping of near-duplicate images")
        self.c.setAuthor("H. Oğuz Bolat")
        self.n = 0

    def slide(self, title: str | None = None, kicker: str | None = None):
        if self.n:
            self.c.showPage()
        self.n += 1
        c = self.c
        if title:
            c.setFillColor(HexColor(BLUE))
            c.rect(MARGIN, H - 72, 5, 30, stroke=0, fill=1)
            c.setFillColor(HexColor(INK))
            c.setFont("DejaVu-Bold", 25)
            c.drawString(MARGIN + 16, H - 64, title)
            if kicker:
                c.setFillColor(HexColor(INK_2))
                c.setFont("DejaVu", 13)
                c.drawString(MARGIN + 16, H - 86, kicker)
            c.setFillColor(HexColor(INK_2))
            c.setFont("DejaVu", 9)
            c.drawString(MARGIN, 24, "foldlink · H. Oğuz Bolat")
            c.drawRightString(W - MARGIN, 24, str(self.n))
        return c

    def save(self):
        self.c.save()


def table(c, rows, x, y_top, widths, size=12, bold_cells=(), align_right_from=1):
    data = [[Paragraph(str(v), style(size, bold=(r == 0 or (r, k) in bold_cells),
                                     alignment=2 if k >= align_right_from else 0))
             for k, v in enumerate(row)] for r, row in enumerate(rows)]  # fmt: skip
    t = Table(data, colWidths=widths)
    t.setStyle(TableStyle([
        ("LINEBELOW", (0, 0), (-1, 0), 1, HexColor(INK)),
        ("LINEBELOW", (0, 1), (-1, -1), 0.5, HexColor(RULE)),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))  # fmt: skip
    _, h = t.wrap(sum(widths), H)
    t.drawOn(c, x, y_top - h)
    return h


def box(c, x, y, w, h, title, sub=None, fill=SURFACE_2):
    c.setFillColor(HexColor(fill))
    c.setStrokeColor(HexColor(RULE))
    c.roundRect(x, y, w, h, 8, stroke=1, fill=1)
    c.setFillColor(HexColor(INK))
    para(c, f"<b>{title}</b>", x + 8, y + h - 10, w - 16, style(12, alignment=1))
    if sub:
        para(c, sub, x + 8, y + h - 44, w - 16, style(10, INK_2, alignment=1))


def arrow(c, x1, y1, x2, y2):
    c.setStrokeColor(HexColor(INK_2))
    c.setFillColor(HexColor(INK_2))
    c.setLineWidth(1.2)
    c.line(x1, y1, x2, y2)
    v = np.array([x2 - x1, y2 - y1], dtype=float)
    v /= np.linalg.norm(v)
    n = np.array([-v[1], v[0]])
    tip = np.array([x2, y2])
    a, b = tip - 8 * v + 4 * n, tip - 8 * v - 4 * n
    path = c.beginPath()
    path.moveTo(*tip)
    path.lineTo(*a)
    path.lineTo(*b)
    path.close()
    c.drawPath(path, stroke=0, fill=1)


def build() -> Path:
    BUILD.mkdir(parents=True, exist_ok=True)
    pr_png, forest_png = BUILD / "pr_curves.png", BUILD / "forest.png"
    chart_pr_curves(pr_png)
    chart_forest(forest_png)
    leak_png = BUILD / "leakage.png"
    chart_leakage(leak_png)
    seg = ROOT / "data/segmentation"
    cmp_ = json.loads((seg / "compare/summary.json").read_text())
    ext = json.loads((seg / "external_cvc-colonDB/summary.json").read_text())
    colon = json.loads((ROOT / "data/scenes/frozen_cvc-colonDB/summary.json").read_text())

    model = json.loads((MODELS / "pairwise_cvc-clinicDB_all/metrics.json").read_text())
    single = model["baseline_best_single_feature"]
    scenes = json.loads((ROOT / "data/scenes/pairwise_cvc-clinicDB_all/metrics.json").read_text())
    abl = json.loads((REPORTS / "ablation_cvc-clinicDB/summary.json").read_text())
    rf = scenes["average_recall95"]
    worst_recall = min(f["pair_recall"] for f in rf["folds"])

    out = OUT_DIR / "foldlink_slides.pdf"
    deck = Deck(out)
    tw = W - 2 * MARGIN

    # 1 Title
    c = deck.slide()
    c.setFillColor(HexColor(BLUE))
    c.rect(MARGIN, 300, 6, 96, stroke=0, fill=1)
    c.setFillColor(HexColor(INK))
    c.setFont("DejaVu-Bold", 54)
    c.drawString(MARGIN + 24, 344, "foldlink")
    para(c, "Leakage-aware grouping of near-duplicate images<br/>in medical imaging datasets",
         MARGIN + 26, 334, 700, style(22, INK_2, leading=30))  # fmt: skip
    para(c, "<b>H. Oğuz Bolat</b>", MARGIN + 26, 200, 600, style(16))
    para(c, "github.com/hogib/foldlink", MARGIN + 26, 174, 600, style(13, INK_2))

    # 2 Problem
    c = deck.slide("Video-derived datasets hide near-duplicates",
                   "A random split puts copies of test images into the training set")  # fmt: skip
    fw = (tw - 3 * 10) / 4
    fh = fw * 288 / 384
    for k, fid in enumerate((1, 8, 16, 24)):
        c.drawImage(str(FRAMES / f"{fid}.png"), MARGIN + k * (fw + 10), H - 116 - fh, fw, fh)
    para(c, "CVC-ClinicDB, sequence 1: frames 1, 8, 16 and 24 of 25, all showing the same polyp",
         MARGIN, H - 124 - fh, tw, style(10, INK_2))  # fmt: skip
    bullets(c, [
        "CVC-ClinicDB: <b>612 frames from 29 colonoscopy sequences</b>; neighbouring frames "
        "differ only by camera motion.",
        "Random or k-fold splits place near-identical frames on both sides of the "
        "train/test boundary, so scores reward memorisation.",
        "Grouping by sequence fixes this, but sequence or patient IDs are often not "
        "released, or are lost when datasets are merged and re-uploaded.",
    ], MARGIN, H - 150 - fh, tw, size=14, gap=6)  # fmt: skip

    # 3 Goal
    c = deck.slide("Goal: recover the grouping from the data itself")
    c.setFillColor(HexColor(SURFACE_2))
    c.roundRect(MARGIN, H - 220, tw, 104, 10, stroke=0, fill=1)
    para(c, "<b>Input</b>  images and their segmentation masks<br/>"
            "<b>Output</b>  one <b>scene ID</b> per image, ready for group-aware splitting "
            "(e.g. scikit-learn <font name='DejaVu-Oblique'>GroupKFold</font>)",
         MARGIN + 22, H - 134, tw - 44, style(17, leading=30))  # fmt: skip
    bullets(c, [
        "No metadata needed at inference time: learn where ground truth exists "
        "(ClinicDB sequence IDs), apply where it does not.",
        "Judge the result by what matters for leakage: how many same-sequence image pairs "
        "a scene-grouped split would still separate.",
        "Original idea: describe each image by its <b>bounding-box metadata</b> (size, "
        "overlap, centring) and let a gradient-boosted model link duplicates. "
        "Extended with cheap appearance features; the ablation tests both.",
    ], MARGIN, H - 250, tw, size=15)  # fmt: skip

    # 4 Pipeline
    c = deck.slide("Pipeline", "From masks and images to one scene ID per image")
    bw, bh = 122, 92
    step = (tw - bw) / 5
    xs = [MARGIN + k * step for k in range(6)]
    top, low = 300, 170
    box(c, xs[0], top, bw, bh, "Images", "RGB frames")
    box(c, xs[0], low, bw, bh, "Masks", "lesion segmentation")
    box(c, xs[1], top, bw, bh, "Image features", "hashes, colour histogram, thumbnail (5)")
    box(c, xs[1], low, bw, bh, "Box features", "size, shape, position (14)")
    mid = (top + low) / 2
    box(c, xs[2], mid, bw, bh, "Pair features", "19 per pair; 186,966 ClinicDB pairs")
    box(c, xs[3], mid, bw, bh, "LightGBM", "P(same scene) per pair; nested grouped CV")
    box(c, xs[4], mid, bw, bh, "Clustering", "average linkage; threshold from other folds")
    box(c, xs[5], mid, bw, bh, "Scene IDs", "one per image → GroupKFold", fill="#e3effc")
    for y in (top, low):
        arrow(c, xs[0] + bw, y + bh / 2, xs[1] - 2, y + bh / 2)
        arrow(c, xs[1] + bw, y + bh / 2, xs[2] - 2, mid + bh / 2 + (12 if y == top else -12))
    for k in range(2, 5):
        arrow(c, xs[k] + bw, mid + bh / 2, xs[k + 1] - 2, mid + bh / 2)
    para(c, "Scene membership is a relation between images, so the model scores <b>pairs</b>; "
            "clustering turns pair probabilities into groups.",
         MARGIN, 140, tw, style(14, INK_2))  # fmt: skip

    # 5 Features
    c = deck.slide("Features", "Cheap, interpretable, computed once per image")
    col = (tw - 30) / 2
    for k, (head, per_image, per_pair) in enumerate([
        ("Box features (from masks)",
         ["Relative width, height and area of the largest lesion",
          "Aspect ratio and fill ratio (in pixels)",
          "Centre position and offset from the image centre",
          "Number of lesions"],
         "Absolute differences, log ratios of area and aspect, box IoU, centroid shift"),
        ("Image features",
         ["64-bit difference hash and perceptual hash",
          "RGB histogram, 16 bins per channel",
          "32 × 32 grayscale thumbnail"],
         "Hamming distances, histogram L1 and Bhattacharyya, thumbnail correlation"),
    ]):  # fmt: skip
        x = MARGIN + k * (col + 30)
        c.setFillColor(HexColor(SURFACE_2))
        c.roundRect(x, 90, col, H - 210, 10, stroke=0, fill=1)
        para(c, f"<b>{head}</b>", x + 18, H - 140, col - 36, style(17))
        para(c, "Per image", x + 18, H - 176, col - 36, style(11, INK_2))
        bullets(c, per_image, x + 18, H - 196, col - 36, size=13, gap=4)
        para(c, "Per pair", x + 18, 190, col - 36, style(11, INK_2))
        para(c, per_pair, x + 18, 170, col - 36, style(13))
    para(c, "Geometry is normalised by image size, so datasets of different resolution "
            "are comparable.", MARGIN, 76, tw, style(11, INK_2))  # fmt: skip

    # 6 Leakage-safe evaluation
    c = deck.slide("The leak detector must not leak",
                   "Every modelling choice is made without seeing the sequences it is scored on")  # fmt: skip
    rows = [
        ["Step", "Safeguard"],
        ["Classifier evaluation", "5-fold cross-validation grouped by sequence; pairs that "
                                  "cross a fold boundary are dropped"],
        ["Boosting rounds", "Chosen by a nested grouped CV inside each training split"],
        ["Clustering threshold", "For each fold, chosen on the other folds only"],
        ["Uncertainty", "Bootstrap over sequences, the independent unit, not over pairs"],
        ["Held-out test", "CVC-ColonDB used once, after a registered protocol and a "
                          "git-tagged freeze; the code refuses it otherwise"],
        ["Reproducibility", "Every output stores commit, parameters, package versions and "
                            "input file hashes; 83 unit tests"],
    ]  # fmt: skip
    table(c, rows, MARGIN, H - 116, [230, tw - 230], size=14, align_right_from=9)
    para(c, "Example: a fixed 300-round budget overfits (validation loss bottoms out at "
            "29–65 rounds). Reading the stopping point off the validation folds would leak; "
            "nested selection picked 37–49 rounds and raised PR-AUC from 0.777 to "
            f"{model['pooled']['pr_auc']:.3f}.", MARGIN, 120, tw, style(13, INK_2))  # fmt: skip

    # 7 Data
    c = deck.slide("Data", "Two polyp segmentation datasets from colonoscopy video")
    table(c, [
        ["Dataset", "Images", "Resolution", "Sequence IDs", "Role"],
        ["CVC-ClinicDB", "612", "384 × 288", "Yes (29)", "Training and evaluation"],
        ["CVC-ColonDB", "380", "574 × 500", "No", "Held-out test set"],
    ], MARGIN, H - 120, [200, 110, 150, 150, tw - 610], size=14, align_right_from=1)  # fmt: skip
    para(c, "<b>Data quality issues found and handled</b>", MARGIN, H - 250, tw, style(15))
    bullets(c, [
        "ClinicDB masks are RGB with anti-aliased edges: 138 of 612 are not binary; "
        "binarised at 127.",
        "Single-pixel mask fragments in both datasets; components under 0.1 % of the image "
        "dropped. 30 ClinicDB frames then show two or three lesions.",
        "ClinicDB metadata points to a <font name='DejaVu-Oblique'>TIFF/</font> folder "
        "that ships as <font name='DejaVu-Oblique'>TIF/</font>; PNG copies used.",
    ], MARGIN, H - 280, tw, size=13, gap=6)  # fmt: skip

    # 8 Classifier
    c = deck.slide("Result 1: pairwise classifier",
                   "Out-of-fold, CVC-ClinicDB, 5 folds grouped by sequence")  # fmt: skip
    table(c, [
        ["Model", "PR-AUC", "ROC-AUC"],
        ["LightGBM, all 19 features", f"{model['pooled']['pr_auc']:.3f}",
         f"{model['pooled']['roc_auc']:.3f}"],
        ["Best single feature (histogram Bhattacharyya)", f"{single['pr_auc']:.3f}",
         f"{single['roc_auc']:.3f}"],
        ["Chance", "0.174", "0.500"],
    ], MARGIN, H - 120, [520, 160, 160], size=15, bold_cells={(1, 1), (1, 2)})  # fmt: skip
    bullets(c, [
        f"Scored on {model['pooled']['pairs']:,} validation pairs "
        f"({model['pooled']['positives']:,} same-sequence).",
        "Per-fold PR-AUC 0.70–0.89: some sequences are much harder to group than others.",
        "The single colour-histogram distance already does most of the work; whether the "
        "learned combination is better is tested on slide 11.",
    ], MARGIN, H - 290, tw, size=14)  # fmt: skip

    # 9 Scene recovery
    c = deck.slide("Result 2: scene recovery",
                   "Thresholds chosen on the other folds; 29 true sequences")  # fmt: skip
    def srow(key, label):
        p = scenes[key]["pooled"]
        return [label, f"{p['ari']:.3f}", f"{p['pair_precision']:.3f}",
                f"{p['pair_recall']:.3f}", str(p["scenes"])]  # fmt: skip
    table(c, [
        ["Clustering, threshold objective", "ARI", "Pair precision", "Pair recall", "Scenes"],
        srow("average_ari", "Average linkage, maximise ARI"),
        srow("average_f2", "Average linkage, maximise F2"),
        srow("average_recall95", "Average linkage, recall ≥ 0.95"),
        srow("cc_ari", "Connected components, maximise ARI"),
    ], MARGIN, H - 116, [380, 100, 150, 130, tw - 760], size=14,
       bold_cells={(1, 1), (1, 2), (3, 3)})  # fmt: skip
    bullets(c, [
        "<b>Splitting a sequence leaks; merging sequences only coarsens folds.</b> "
        "So the threshold can be chosen for pair recall rather than ARI.",
        f"The recall floor holds on unseen folds: <b>{rf['pooled']['pair_recall']:.1%}</b> of "
        f"same-sequence pairs kept together (worst fold {worst_recall:.1%}), at the cost of "
        f"{rf['pooled']['scenes']} scenes for 29 sequences.",
        "Average linkage beats connected components, which chains scenes through single "
        "false-positive edges.",
    ], MARGIN, H - 300, tw, size=14, gap=6)  # fmt: skip

    # 10 Ablation
    c = deck.slide("Result 3: appearance carries the signal",
                   "Feature-group ablation, full pipeline rerun per group")  # fmt: skip
    iw = 430
    c.drawImage(str(pr_png), MARGIN - 6, 70, iw, iw * 4.3 / 5.6)
    x = MARGIN + iw + 20
    bullets(c, [
        f"<b>Box geometry alone</b> reaches PR-AUC {abl['box']['pr_auc']:.3f}: almost three "
        "times chance, far below appearance.",
        "Box features add precision only at <b>low recall</b>; the image-only and combined "
        "curves cross near recall 0.73.",
        "Leakage-safe clustering works <b>above</b> that crossover: at the recall floor the "
        f"image-only scenes are purer (pair precision "
        f"{abl['image']['scenes']['average_recall95']['pair_precision']:.3f} vs "
        f"{abl['all']['scenes']['average_recall95']['pair_precision']:.3f}) at the same recall.",
    ], x, H - 120, W - MARGIN - x, size=14, gap=10)  # fmt: skip

    # 11 Bootstrap
    c = deck.slide("Result 4: what the evidence supports",
                   "Sequence-level bootstrap, 2,000 replicates, paired comparisons")  # fmt: skip
    iw = 540
    c.drawImage(str(forest_png), MARGIN - 8, 100, iw, iw * 3.6 / 6.8)
    x = MARGIN + iw + 16
    y = H - 122
    y -= para(c, "<b>Established</b>", x, y, W - MARGIN - x, style(15)) + 4
    y -= bullets(c, ["Appearance beats lesion geometry by a wide margin."],
                 x, y, W - MARGIN - x, size=13) + 10  # fmt: skip
    y -= para(c, "<b>Not established</b>", x, y, W - MARGIN - x, style(15)) + 4
    y -= bullets(c, ["Any effect of adding box features to image features.",
                     "Any gain of the learned model over the best single histogram distance."],
                 x, y, W - MARGIN - x, size=13) + 10  # fmt: skip
    para(c, "Filled dot: interval excludes zero. Models and thresholds held fixed; "
            "intervals reflect variation over the 29 sequences.",
         MARGIN, 84, iw, style(10, INK_2))  # fmt: skip

    # Leakage magnitude
    c = deck.slide("Result 5: random splits inflate Dice by 0.12",
                   "U-Net, one fixed recipe, 5-fold CV on ClinicDB; nothing tuned on validation data")  # fmt: skip
    iw = 540
    c.drawImage(str(leak_png), MARGIN - 8, 150, iw, iw * 3.3 / 6.8)
    x = MARGIN + iw + 16
    r, sc = cmp_["dice_random_minus_sequence"], cmp_["dice_scene_minus_sequence"]
    bullets(c, [x.replace("-0.", "−0.") for x in [
        f"<b>Random split:</b> {r['estimate']:+.3f} Dice over the sequence-grouped "
        f"reference [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}].",
        f"<b>foldlink scene split:</b> {sc['estimate']:+.3f} "
        f"[{sc['ci95'][0]:+.3f}, {sc['ci95'][1]:+.3f}]: the inflation is gone, "
        "without any metadata.",
        f"Held-out ColonDB Dice is {ext['all_images']['dice']['estimate']:.3f}: the grouped "
        "estimate is far closer; the rest of the gap is partly domain shift.",
    ]], x, H - 130, W - MARGIN - x, size=13, gap=10)  # fmt: skip
    para(c, "Intervals: paired bootstrap over the 29 sequences (CV) and over the frozen "
            "ColonDB scenes (held-out), 2,000 replicates.", MARGIN, 136, iw,
         style(10, INK_2))  # fmt: skip

    # Held-out evaluation and the duplicate rule
    c = deck.slide("Result 6: the held-out test, and a rule that failed",
                   "CVC-ColonDB, evaluated once under the registered protocol")  # fmt: skip
    def erow(key, label):
        e = ext[key]
        return [label, str(e["images"]), f"{e['dice']['estimate']:.3f}",
                f"[{e['dice']['ci95'][0]:.3f}, {e['dice']['ci95'][1]:.3f}]"]  # fmt: skip
    table(c, [
        ["Analysis", "Images", "Dice", "95 % CI"],
        erow("all_images", "All images (registered sensitivity analysis)"),
        erow("primary_excluding_cross_duplicates",
             "Flagged duplicates excluded (registered primary)"),
    ], MARGIN, H - 116, [520, 100, 100, tw - 720], size=14)  # fmt: skip
    bullets(c, [
        f"The registered duplicate rule flagged <b>{colon['cross_duplicates']} of "
        f"{colon['images']}</b> ColonDB images as copies of ClinicDB images.",
        "A visual audit of the strongest matches (probability 0.73–0.77; none higher) "
        "found <b>different polyps in different scenes</b>: no real duplicates.",
        "The pairwise model was trained only within ClinicDB; its probabilities are not "
        "calibrated across datasets. The flag selected the least ClinicDB-like images, "
        "hence the lower primary score.",
        "Both analyses are reported as registered; the all-images result is the meaningful "
        "one. Cross-dataset use needs recalibration.",
    ], MARGIN, H - 250, tw, size=14, gap=6)  # fmt: skip

    # 12 Take-aways
    c = deck.slide("Take-aways")
    items = [
        ("Random splits overstate segmentation quality; foldlink fixes it.",
         f"Random CV inflates Dice by {cmp_['dice_random_minus_sequence']['estimate']:.2f}; "
         "splitting by foldlink scenes matches the true-sequence split, without metadata."),
        ("Near-duplicate groups can be recovered from the data.",
         f"{rf['pooled']['pair_recall']:.1%} of same-sequence pairs kept together on unseen "
         "folds."),
        ("Bounding-box metadata alone is not enough.",
         "Appearance features carry most of the signal; a colour-histogram distance is a "
         "strong baseline."),
        ("Within-dataset calibration does not transfer across datasets.",
         "The registered cross-dataset duplicate rule failed; reported as such."),
    ]  # fmt: skip
    y = H - 116
    for k, (head, body) in enumerate(items, 1):
        c.setFillColor(HexColor(BLUE))
        c.setFont("DejaVu-Bold", 22)
        c.drawString(MARGIN, y - 22, str(k))
        h1 = para(c, f"<b>{head}</b>", MARGIN + 36, y, tw - 36, style(17))
        h2 = para(c, body, MARGIN + 36, y - h1 - 2, tw - 36, style(14, INK_2))
        y -= h1 + h2 + 18

    # 13 Next steps
    c = deck.slide("Next steps")
    bullets(c, [
        "<b>Cross-dataset calibration.</b> Train or calibrate the pairwise model on pairs "
        "spanning datasets, so duplicates between datasets can be detected reliably.",
        "<b>More annotated sequences.</b> Settle the open comparisons (box features, learned "
        "model vs. histogram) on further datasets with sequence annotations.",
        "<b>Robustness of the leakage result.</b> Repeat WP8 with more seeds and other "
        "architectures.",
        "<b>Packaging.</b> A command-line tool that turns an image folder into scene IDs.",
    ], MARGIN, H - 120, tw, size=16, gap=14)  # fmt: skip

    # 14 Close
    c = deck.slide()
    c.setFillColor(HexColor(INK))
    c.setFont("DejaVu-Bold", 40)
    c.drawString(MARGIN, 330, "Thank you")
    para(c, "Questions and discussion", MARGIN, 300, 600, style(20, INK_2))
    para(c, "<b>Code</b>  github.com/hogib/foldlink (MIT)<br/>"
            "<b>Reproduce</b>  uv sync, then the commands in the README; every result above "
            "is regenerated from the repository",
         MARGIN, 220, tw, style(13, leading=22))  # fmt: skip

    deck.save()
    return out


if __name__ == "__main__":
    print(build())
