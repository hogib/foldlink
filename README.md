# foldlink

**Leakage-aware grouping of near-duplicate images in medical imaging datasets.**

foldlink detects images that depict the same scene, such as consecutive frames of one
endoscopy video, and assigns each image a scene identifier. Splitting a dataset by scene
rather than by image keeps near-duplicates on the same side of every train/test boundary
and removes a common source of inflated evaluation results.

> **Project status:** under active development. The full pipeline from raw data to scene
> assignments (work packages 0–5) is complete and evaluated on CVC-ClinicDB; the
> feature ablation and downstream leakage experiments are next. See [Roadmap](#roadmap).

## Contents

- [Motivation](#motivation)
- [Approach](#approach)
- [Results to date](#results-to-date)
- [Datasets](#datasets)
- [Installation and usage](#installation-and-usage)
- [Evaluation protocol](#evaluation-protocol)
- [Roadmap](#roadmap)
- [License](#license)

## Motivation

Many public medical imaging datasets are assembled from video. CVC-ClinicDB, for
instance, contains 612 colonoscopy frames drawn from 29 video sequences; frames from the
same sequence show the same polyp under small changes in viewpoint and lighting.

When such a dataset is split at random or by standard k-fold cross-validation,
near-identical copies of test images appear in the training set. Reported performance
then reflects memorisation as well as generalisation, and comparisons between methods
become unreliable.

Grouping by sequence or patient identifier prevents this, but the identifiers are often
not distributed, or are lost when datasets are merged and redistributed. foldlink
recovers the grouping from the data itself. Its output, one scene identifier per image,
plugs directly into group-aware splitters such as scikit-learn's `GroupKFold`.

## Approach

```
segmentation masks ──► box features ───┐
                                       ├──► pair features ──► LightGBM ──► P(same scene)
images ──────────────► image features ─┘                                       │
                                                                               ▼
                          scene identifiers ◄── graph clustering ◄── pairwise similarity graph
```

**1. Per-image features.**

- *Bounding-box features*, derived from the segmentation masks: relative width, height
  and area of the primary lesion, aspect ratio, mask fill ratio, centre position and
  offset from the image centre, and lesion count. All quantities are normalised by image
  size so that datasets with different resolutions are comparable.
- *Image features*, which separate scenes whose lesions happen to have similar
  geometry: 64-bit difference and perceptual hashes, per-channel RGB histograms, and a
  32×32 grayscale thumbnail.

**2. Pair features.** Scene membership is a relation between images, so the model
operates on pairs. Each pair is described by differences of box features, bounding-box
overlap (IoU) in normalised coordinates, hash Hamming distances, histogram distances
and thumbnail correlation.

**3. Pairwise classifier.** A gradient-boosted classifier (LightGBM) estimates the
probability that two images belong to the same scene. It is trained on datasets that
provide ground-truth grouping; in CVC-ClinicDB, two frames form a positive pair when they
share a sequence identifier.

The classifier is itself evaluated with group-aware cross-validation: folds are formed by
sequence, and pairs that would cross a fold boundary are excluded. Without this
precaution the leakage detector would be subject to the same leakage it is designed to
detect. For the same reason, the number of boosting rounds is chosen by a nested,
equally group-aware cross-validation inside each training split; the outer validation
folds are never used for any modelling decision.

**4. Scene clustering.** Pairwise probabilities define a weighted graph over images.
Scenes are obtained by connected components on the thresholded graph (baseline) and by
average-linkage agglomerative clustering, which is less prone to chaining unrelated
images through a single false-positive edge.

The clustering threshold is selected on out-of-fold predictions, with the threshold for
each fold chosen on the remaining folds only. Because the two possible errors are not
equally costly, three selection objectives are compared. Splitting one sequence into
several scenes lets duplicates fall on both sides of a split, which is exactly the leak
foldlink is meant to prevent; merging distinct sequences only makes the resulting folds
coarser. Besides the balanced adjusted Rand index (ARI), foldlink therefore offers F2
(recall weighted four times as much as precision) and a recall floor (the strictest
threshold that keeps at least 95 % of same-sequence pairs together).

## Results to date

All results are on CVC-ClinicDB with five-fold cross-validation grouped by video
sequence.

### Pairwise classifier (WP4)

| Model | PR-AUC | ROC-AUC |
|---|---|---|
| LightGBM, all 19 pair features, nested round selection | **0.794** | **0.923** |
| Best single feature (RGB histogram, Bhattacharyya coefficient) | 0.736 | 0.911 |
| Chance | 0.174 | 0.500 |

Scores are pooled over the 37,223 out-of-fold pairs whose images both lie in the same
validation fold (6,477 same-scene pairs; chance PR-AUC equals this 17.4 % prevalence).
Per-fold PR-AUC ranges from 0.70 to 0.89, indicating that some sequences are markedly
harder to group than others. Nested selection chose 37–49 boosting rounds per fold.
Compared with a fixed budget of 300 rounds, it raised pooled PR-AUC from 0.777 and
lowered out-of-fold log loss in every fold, giving better-calibrated probabilities for
the clustering stage.

### Scene recovery (WP5)

Out-of-fold scene assignments for all 612 ClinicDB images. Pair recall is the share of
same-sequence image pairs placed in the same scene; `1 − recall` is the share of
duplicate pairs that a scene-grouped split could still separate.

| Clustering | Threshold objective | ARI | NMI | Pair precision | Pair recall | Scenes |
|---|---|---|---|---|---|---|
| Average linkage | ARI | **0.757** | 0.913 | **0.750** | 0.782 | 52 |
| Average linkage | F2 | 0.742 | **0.914** | 0.691 | 0.822 | 42 |
| Average linkage | Recall ≥ 0.95 | 0.493 | 0.835 | 0.354 | **0.968** | 16 |
| Connected components | ARI | 0.563 | 0.848 | 0.486 | 0.722 | 94 |
| Connected components | F2 | 0.543 | 0.848 | 0.429 | 0.822 | 56 |
| Connected components | Recall ≥ 0.95 | 0.458 | 0.805 | 0.327 | 0.945 | 25 |

The data contain 29 true sequences.

- **Average linkage outperforms connected components under every objective.** Connected
  components must use a high threshold to avoid chaining scenes through single
  false-positive edges, and still both merges and fragments sequences.
- **The recall floor holds on unseen folds.** Thresholds chosen to keep 95 % of
  duplicate pairs together on the other folds achieve 96.8 % pooled recall (lowest single
  fold: 85.6 %). The cost is coarser grouping: 16 scenes for 29 sequences, which still
  supports five-fold grouped cross-validation.
- **No threshold achieves high precision and high recall at once.** The remaining
  headroom lies in the pairwise classifier rather than in the clustering stage.

For producing leakage-safe splits, average linkage with the recall floor is the
recommended setting; ARI-optimal clustering is better suited to recovering the sequence
structure itself.

### Single-feature analysis (WP3)

Each pair feature was evaluated on its own as a predictor of whether two
frames come from the same video sequence (186,966 pairs, 6,477 or 3.5 % positive).
Values are ROC AUC; 0.5 corresponds to chance.

| Feature group | Pair feature | ROC AUC |
|---|---|---|
| Image | RGB histogram, Bhattacharyya coefficient | 0.905 |
| Image | RGB histogram, L1 distance | 0.899 |
| Image | Thumbnail, Pearson correlation | 0.851 |
| Image | Perceptual hash, Hamming distance | 0.778 |
| Image | Difference hash, Hamming distance | 0.774 |
| Box | Aspect ratio, absolute log ratio | 0.729 |
| Box | Box height difference | 0.710 |
| Box | Box area, absolute log ratio | 0.707 |
| Box | Centroid displacement | 0.692 |
| Box | Bounding-box IoU | 0.690 |
| Box | Remaining eight box features | 0.540 – 0.670 |

Two observations guide the next steps:

- Lesion geometry alone is a weak signal; appearance features carry most of the
  information. Quantifying this precisely is the purpose of the feature-group ablation
  (WP6).
- These are single-feature results over all frame pairs within a sequence, including
  frames far apart in time. Combining all features in the classifier improves PR-AUC by
  0.06 over the best single feature: a consistent gain, though appearance remains the
  dominant signal.

The figures are produced by `python -m foldlink.pairs` (WP3), which writes the full
per-feature results to `data/features/pairs_cvc-clinicDB.report.json`.

## Datasets

| Dataset | Source | Images | Resolution | Sequence IDs | Role |
|---|---|---|---|---|---|
| CVC-ClinicDB | [Kaggle: `balraj98/cvcclinicdb`](https://www.kaggle.com/datasets/balraj98/cvcclinicdb) | 612 | 384×288 | Yes (29) | Training and ground truth |
| CVC-ColonDB | [Kaggle: `longvil/cvc-colondb`](https://www.kaggle.com/datasets/longvil/cvc-colondb) | 380 | 574×500 | No | Inference |

Both are polyp segmentation datasets derived from colonoscopy video. They are not
redistributed with this repository; consult the original dataset publications for terms
of use.

Quality notes observed during preparation:

- CVC-ClinicDB masks are stored as RGB with anti-aliased edges; 138 of 612 masks contain
  intermediate values. Masks are binarised at a threshold of 127.
- Both datasets contain isolated single-pixel mask fragments. Connected components below
  0.1 % of the image area are discarded. After filtering, 30 ClinicDB frames contain two
  or three lesions; every ColonDB frame contains exactly one.
- The ClinicDB `metadata.csv` refers to a `TIFF/` folder that is distributed as `TIF/`;
  foldlink uses the PNG copies.

## Installation and usage

foldlink requires Python 3.13 and [uv](https://docs.astral.sh/uv/).

```sh
git clone https://github.com/hogib/foldlink.git
cd foldlink
uv sync
```

Download the datasets into `data/` (requires [Kaggle API
credentials](https://www.kaggle.com/docs/api)); datasets already present are skipped:

```sh
uv run python -m foldlink.download
```

Extract per-image features into `data/features/`:

```sh
uv run python -m foldlink.boxes     # box_<dataset>.csv
uv run python -m foldlink.images    # image_<dataset>.npz
uv run python -m foldlink.pairs     # pairs_<dataset>.npz and pairs_<dataset>.report.json
```

Train and cross-validate the pairwise classifier (logs every boosting step; outputs go to
`data/models/pairwise_<dataset>_<features>/`):

```sh
uv run python -m foldlink.model --dataset cvc-clinicDB --features all
```

Cluster the out-of-fold probabilities into scenes and evaluate them (outputs go to
`data/scenes/<model>/`, including `scenes.csv` with one scene column per clustering
method and threshold objective):

```sh
uv run python -m foldlink.cluster --dataset cvc-clinicDB
```

Every generated file is accompanied by a `.provenance.json` record containing the
command line, parameters, git commit, package versions and SHA-256 hashes of all
inputs.

Run the test suite:

```sh
uv run pytest
```

### Repository layout

```
src/foldlink/
├── data.py         dataset loaders (one record per image)
├── download.py     Kaggle download with integrity check
├── boxes.py        bounding-box features from masks          (WP1)
├── images.py       hash, histogram and thumbnail features    (WP2)
├── pairs.py        pair features, labels and feature report  (WP3)
├── model.py        pairwise LightGBM, nested grouped CV      (WP4)
├── cluster.py      scene clustering and threshold selection  (WP5)
├── tables.py       feature table I/O
└── provenance.py   provenance records for generated files
tests/              unit tests and checks against the real datasets
```

## Evaluation protocol

1. **Pairwise detection:** precision, recall and PR-AUC of the same-scene classifier on
   held-out ClinicDB sequences.
2. **Scene recovery:** adjusted Rand index and normalised mutual information between
   predicted scenes and ClinicDB sequence identifiers, together with pair precision and
   pair recall. Pair recall bounds the duplicates a scene-grouped split can still
   separate.
3. **Leakage magnitude:** a segmentation model trained and evaluated under a random split
   and under a scene-grouped split. The difference in Dice and IoU quantifies the
   optimism that foldlink removes, and is the primary measure of its practical value.

## Roadmap

| WP | Work package | Depends on | Status |
|---|---|---|---|
| 0 | Dataset loading and download | – | Done |
| 1 | Bounding-box features | 0 | Done |
| 2 | Image features | 0 | Done |
| 3 | Pair construction and labels | 1, 2 | Done |
| 4 | Pairwise LightGBM with group-aware cross-validation | 3 | Done |
| 5 | Scene clustering and threshold selection | 4 | Done |
| 6 | Feature-group ablation (box / image / combined) | 5 | Next |
| 7 | Inference on CVC-ColonDB and visual audit; cross-dataset duplicates | 5 | Planned |
| 8 | Leakage magnitude experiment with a segmentation model | 5 | Planned |
| 9 | Command-line interface | 5 | Planned |

Open design question: whether CVC-ColonDB is reserved as a final held-out test set,
which determines the scope of WP7 and WP8.

## License

Released under the [MIT License](LICENSE). The datasets are subject to their own
licenses and are not covered by this repository's license.
