# foldlink

**Leakage-aware grouping of near-duplicate images in medical imaging datasets.**

foldlink detects images that depict the same scene, such as consecutive frames of one
endoscopy video, and assigns each image a scene identifier. Splitting a dataset by scene
rather than by image keeps near-duplicates on the same side of every train/test boundary
and removes a common source of inflated evaluation results.

> **Project status:** the pipeline, its ablation and the leakage experiment are complete.
> Development used CVC-ClinicDB only; CVC-ColonDB was held out and evaluated once under a
> protocol registered before the freeze (git tag `freeze-1`, [PROTOCOL.md](PROTOCOL.md)).
> See [Roadmap](#roadmap).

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

Development results are on CVC-ClinicDB with five-fold cross-validation grouped by video
sequence; the held-out results are on CVC-ColonDB, evaluated once after the freeze.

### Leakage magnitude (WP8)

A U-Net (ImageNet-pretrained ResNet-34 encoder) was trained with one fixed recipe and
cross-validated on ClinicDB under three split types. Nothing was tuned on validation
data. Intervals come from a paired bootstrap over sequences (2,000 replicates).

| Cross-validation split | Mean Dice [95 % CI] | Mean IoU [95 % CI] |
|---|---|---|
| Random (images shuffled) | 0.925 [0.907, 0.941] | 0.874 [0.850, 0.895] |
| foldlink scenes (no metadata) | 0.807 [0.747, 0.861] | 0.731 [0.660, 0.795] |
| True sequences (reference) | 0.804 [0.744, 0.856] | 0.729 [0.663, 0.790] |

| Difference from the sequence-grouped reference | Dice [95 % CI] | IoU [95 % CI] |
|---|---|---|
| Random split | **+0.121** [0.074, 0.174] | **+0.145** [0.092, 0.205] |
| foldlink scene split | +0.004 [−0.030, 0.046] | +0.002 [−0.032, 0.043] |

- **A random split inflates Dice by 0.12** relative to an honest, sequence-grouped split.
- **foldlink's scene split removes that inflation without any metadata:** its estimate is
  indistinguishable from the sequence-grouped reference.

### Held-out evaluation on CVC-ColonDB

One model trained on all of ClinicDB with the same recipe, evaluated once on ColonDB
(intervals: bootstrap over the frozen ColonDB scenes).

| Analysis | Images | Mean Dice [95 % CI] | Mean IoU [95 % CI] |
|---|---|---|---|
| All images (registered sensitivity analysis) | 380 | 0.721 [0.627, 0.785] | 0.646 [0.549, 0.714] |
| Excluding flagged cross-dataset duplicates (registered primary analysis) | 103 | 0.555 [0.407, 0.661] | 0.485 [0.345, 0.590] |

Against the external Dice of 0.721, the random-split estimate (0.925) is off by 0.20
and the scene-grouped estimate (0.807) by 0.09. Part of the remaining gap reflects the
domain difference between the two datasets rather than leakage.

**The registered cross-dataset duplicate rule did not work, and the primary analysis
should be read with that in mind.** The rule flagged a ColonDB image when its highest
same-scene probability to any of the 612 ClinicDB images reached 0.15. It flagged 277 of
380 images. A post-freeze visual audit of the highest-scoring pairs (probability
0.73–0.77) found different polyps in different scenes: none was a duplicate, and no pair
exceeded 0.77, whereas true duplicates within ClinicDB reach probabilities near 1. The
classifier was trained on pairs within one dataset only, and its probabilities are not
calibrated for pairs across datasets; taking the maximum over 612 comparisons
compounds this. The flag therefore acts as a similarity-to-ClinicDB filter, and the 103
remaining images are the least ClinicDB-like and hardest. Both analyses are reported as
registered; the all-images analysis is the more meaningful one. Applying foldlink across
datasets requires recalibration, which is future work.

Frozen foldlink grouped the 380 ColonDB images into 76 scenes (largest: 44 images;
28 single images).

### Pairwise classifier (WP4)

| Model | PR-AUC | ROC-AUC |
|---|---|---|
| LightGBM, all 19 pair features, nested round selection | **0.793** | **0.923** |
| Best single feature (RGB histogram, Bhattacharyya coefficient) | 0.736 | 0.911 |
| Chance | 0.174 | 0.500 |

Scores are pooled over the 37,223 out-of-fold pairs whose images both lie in the same
validation fold (6,477 same-scene pairs; chance PR-AUC equals this 17.4 % prevalence).
Per-fold PR-AUC ranges from 0.70 to 0.89, indicating that some sequences are markedly
harder to group than others. Nested selection chose 37–49 boosting rounds per fold.
Compared with a fixed budget of 300 rounds, it raised pooled PR-AUC from 0.777 and
lowered out-of-fold log loss in every fold, giving better-calibrated probabilities for
the clustering stage.

The gain over the best single feature (+0.057 PR-AUC) is not statistically established:
its 95 % sequence-bootstrap interval is [−0.012, 0.135] (see
[Statistical analysis](#statistical-analysis-wp6)).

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

### Feature-group ablation (WP6)

The full pipeline was rerun with three feature sets: the 14 box features only, the 5
image features only, and all 19. Scene metrics use average linkage.

| Features | PR-AUC | ROC-AUC | ARI (ARI-selected) | Recall floor: ARI | Recall floor: pair precision | Recall floor: pair recall | Scenes (recall floor) |
|---|---|---|---|---|---|---|---|
| Box only | 0.487 | 0.766 | 0.452 | 0.266 | 0.184 | 0.964 | 9 |
| Image only | 0.763 | 0.923 | 0.732 | **0.578** | **0.435** | 0.958 | 19 |
| All features | **0.793** | 0.923 | **0.757** | 0.493 | 0.354 | 0.968 | 16 |

![Out-of-fold precision-recall curves of the three classifiers](docs/figures/pr_curves_cvc-clinicDB.png)

- **Lesion geometry carries real but limited signal.** The box-only classifier reaches
  nearly three times the chance PR-AUC, yet falls far short of appearance features.
- **Box features help only in the high-precision regime.** The precision-recall curves
  of the image-only and combined classifiers cross at a recall of about 0.73. Below it,
  adding box features raises precision; above it, the image-only classifier is equal or
  better.
- **Leakage-safe clustering operates above that crossover.** At the recall floor, the
  image-only pipeline produces purer scenes (pair precision 0.435 against 0.354) with
  less over-merging, at the same recall.

### Statistical analysis (WP6)

With only 29 sequences, differences between configurations must be judged against
sampling variability. A sequence-level bootstrap (2,000 replicates) resamples sequences
with replacement and rescores all configurations on each replicate, so comparisons are
paired. Trained models and selected thresholds are held fixed, so the intervals reflect
variation over sequences, not retraining.

| Comparison | Difference [95 % CI] | Replicates favouring the first |
|---|---|---|
| PR-AUC, image only − box only | +0.276 [0.119, 0.421] | 100.0 % |
| PR-AUC, all features − box only | +0.306 [0.178, 0.422] | 100.0 % |
| PR-AUC, all features − image only | +0.030 [−0.019, 0.085] | 85.5 % |
| PR-AUC, all features − best single feature | +0.057 [−0.012, 0.135] | 94.8 % |
| Scene pair precision at the recall floor, image only − all features | +0.081 [−0.029, 0.294] | 89.2 % |

Pair recall at the recall floor is 0.958 [0.912, 0.991] for the image-only pipeline and
0.968 [0.927, 0.997] for the combined one.

- **Established:** appearance features outperform lesion geometry by a wide margin.
- **Not established:** any benefit of adding box features to image features, in either
  direction, and any benefit of the learned classifier over the single best histogram
  distance. Both differences favour the richer model in most replicates, but their
  intervals include zero.
- **The recall floor is robust across sequences:** the lower bound of its interval
  stays above 0.91.

Resolving the remaining comparisons requires more sequences, for example from
additional datasets with sequence annotations, rather than further modelling on
ClinicDB alone.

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
| Box | Aspect ratio, absolute difference | 0.720 |
| Box | Box height difference | 0.710 |
| Box | Box area, absolute log ratio | 0.707 |
| Box | Centroid displacement | 0.692 |
| Box | Bounding-box IoU | 0.690 |
| Box | Remaining eight box features | 0.540 – 0.670 |

Two observations guide the next steps:

- Lesion geometry alone is a weak signal; appearance features carry most of the
  information. The feature-group ablation (WP6) confirms this at the model level.
- These are single-feature results over all frame pairs within a sequence, including
  frames far apart in time. The combined classifier raises PR-AUC by 0.057 over the best
  single feature, but this gain is not statistically established (WP6).

The figures are produced by `python -m foldlink.pairs` (WP3), which writes the full
per-feature results to `data/features/pairs_cvc-clinicDB.report.json`.

## Datasets

| Dataset | Source | Images | Resolution | Sequence IDs | Role |
|---|---|---|---|---|---|
| CVC-ClinicDB | [Kaggle: `balraj98/cvcclinicdb`](https://www.kaggle.com/datasets/balraj98/cvcclinicdb) | 612 | 384×288 | Yes (29) | Training and ground truth |
| CVC-ColonDB | [Kaggle: `longvil/cvc-colondb`](https://www.kaggle.com/datasets/longvil/cvc-colondb) | 380 | 574×500 | No | Held-out test set |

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

Feature-group ablation and its bootstrap analysis (outputs go to `data/reports/`):

```sh
for f in box image; do
  uv run python -m foldlink.model --features $f
  uv run python -m foldlink.cluster --model data/models/pairwise_cvc-clinicDB_$f
done
uv run python -m foldlink.ablation     # table.md, pr_curves.png, summary.json
uv run python -m foldlink.bootstrap    # table.md, summary.json
```

Leakage experiment (needs a GPU and the optional `seg` dependencies) and the held-out
evaluation, which refuses to run unless the checked-out commit carries a `freeze` tag:

```sh
uv sync --extra seg
for s in random scene sequence; do uv run python -m foldlink.segment cv --split $s; done
uv run python -m foldlink.segment final
uv run python -m foldlink.segment compare
uv run python -m foldlink.infer --dataset cvc-colonDB        # frozen scenes, duplicate check
uv run python -m foldlink.segment external --dataset cvc-colonDB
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
├── ablation.py     feature-group ablation report             (WP6)
├── bootstrap.py    sequence-level bootstrap                  (WP6)
├── infer.py        frozen foldlink on new datasets           (WP7)
├── segment.py      segmentation leakage experiment           (WP8)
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
4. **Held-out evaluation:** the registered protocol for CVC-ColonDB, fixed before it was
   used, is in [PROTOCOL.md](PROTOCOL.md).

## Roadmap

| WP | Work package | Depends on | Status |
|---|---|---|---|
| 0 | Dataset loading and download | – | Done |
| 1 | Bounding-box features | 0 | Done |
| 2 | Image features | 0 | Done |
| 3 | Pair construction and labels | 1, 2 | Done |
| 4 | Pairwise LightGBM with group-aware cross-validation | 3 | Done |
| 5 | Scene clustering and threshold selection | 4 | Done |
| 6 | Feature-group ablation (box / image / combined) and bootstrap | 5 | Done |
| 7 | Inference on CVC-ColonDB; cross-dataset duplicate check | 5 | Done (cross-dataset calibration open) |
| 8 | Leakage magnitude experiment with a segmentation model | 5 | Done |
| 9 | Command-line interface | 5 | Planned |

Next steps: calibrate the pairwise classifier for pairs across datasets, and extend the
evaluation to further datasets with sequence annotations.

## License

Released under the [MIT License](LICENSE). The datasets are subject to their own
licenses and are not covered by this repository's license.
