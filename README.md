# foldlink

Group repeated and near-identical images in medical imaging datasets into **scenes**,
so that train/test splits keep every scene on one side and do not leak.

> **Status:** early. Data download and loading (WP0) and box features (WP1) work; sections marked *(planned)*
> describe the intended design and are not implemented yet.

## Why

Many medical image datasets are built from video. CVC-ClinicDB, for example, holds 612
frames taken from 29 colonoscopy sequences: consecutive frames of the same polyp
differ by a few pixels of camera motion. A random or k-fold split puts near-copies of a
test image into the training set, and the reported scores measure memorisation as much as
generalisation.

When the dataset ships sequence or patient IDs, grouping on them fixes this. Often it
does not, or the IDs are lost when datasets are merged and re-uploaded. foldlink recovers
the grouping from the data itself and emits a scene ID per image, ready for
`GroupKFold`-style splitting.

## Method *(planned)*

```
masks ──► per-image box features ─┐
                                  ├─► pair features ──► LightGBM ──► P(same scene)
images ─► per-image image features┘                                     │
                                                                        ▼
                                  scene IDs ◄── graph clustering ◄── thresholded pair graph
```

### 1. Per-image features

**Bounding-box features** come from the segmentation masks. Each connected component of
the mask gives one box. All geometry is expressed relative to the image size, because the
datasets differ in resolution (ClinicDB 384×288, ColonDB 574×500):

- relative width, height and area of the box
- aspect ratio
- box centre, and its offset from the image centre ("centering")
- number of boxes in the image

**Image features** are cheap content descriptors that separate scenes whose boxes happen
to look alike (a mid-sized, roughly centred polyp is common):

- perceptual hash (e.g. pHash/dHash)
- colour histogram
- downsampled grayscale thumbnail, for correlation between pairs

### 2. Pair features

A scene is a relation between images, so the model scores **pairs**. For images *a* and *b*:

- absolute differences of every per-image box feature
- box IoU and overlap after normalising both images to the unit square
- Hamming distance between hashes
- histogram distance (e.g. χ² or Bhattacharyya)
- thumbnail correlation

All n² pairs are fine at the size of these datasets (612² ≈ 375k). For larger datasets,
candidate pairs will be pre-filtered by blocking on coarse features.

### 3. Pairwise classifier

A LightGBM binary classifier predicts P(same scene) for a pair. Training labels come
from datasets that carry ground truth: in CVC-ClinicDB two frames form a positive pair
when they share a `sequence_id`.

**The training itself must not leak.** Pairs are split by sequence with `GroupKFold`, so
no sequence contributes pairs to both the training and validation folds. A random pair
split would let the model memorise specific sequences and overstate how well it detects
duplicates.

### 4. Clustering into scenes

Pair probabilities above a threshold become edges of a graph over images. Scenes are the
clusters of that graph: connected components as the baseline, and average-linkage
agglomerative clustering on `1 − P` as the alternative, since connected components chain
unrelated images through a single false edge. The threshold is tuned on the held-out
sequences.

The output is a CSV with one row per image: `image_path, scene_id`.

### 5. Ablation

The box-only model is the baseline. The comparison between box-only, image-only and
combined features is part of the evaluation: it shows how much mask geometry alone
reveals about duplication.

## Evaluation *(planned)*

1. **Pairwise**: precision, recall and PR-AUC of the same-scene classifier on held-out
   ClinicDB sequences.
2. **Clustering**: adjusted Rand index and NMI between predicted scenes and ClinicDB's
   `sequence_id`.
3. **Leak size**: train a segmentation model under a random split and under a split
   grouped by foldlink scenes, and report the gap in Dice/IoU. That gap measures the
   leak the tool removes, and is the result that matters for users.

## Data

Both datasets are polyp segmentation sets from colonoscopy video, downloaded from Kaggle
with `kagglehub` (needs Kaggle credentials) and copied under `data/`, which is
git-ignored.

| Dataset | Kaggle | Images | Size | Sequence IDs | Role |
|---|---|---|---|---|---|
| CVC-ClinicDB | [`balraj98/cvcclinicdb`](https://www.kaggle.com/datasets/balraj98/cvcclinicdb) | 612 | 384×288 | yes (29) | training + ground truth |
| CVC-ColonDB | [`longvil/cvc-colondb`](https://www.kaggle.com/datasets/longvil/cvc-colondb) | 380 | 574×500 | no | inference |

Expected layout:

```
data/
├── cvc-clinicDB/
│   ├── metadata.csv          # frame_id, sequence_id, image and mask paths
│   ├── class_dict.csv
│   ├── PNG/{Original,Ground Truth}/
│   └── TIF/
└── cvc-colonDB/
    └── CVC-ColonDB/{images,masks}/
```

Download both (skips any that already exist; writes `provenance.json` next to the data):

```sh
uv run python -m foldlink.download              # or: ... download cvc-clinicDB
```

Load them in code with `foldlink.data.load_dataset("cvc-clinicDB")`, which returns one
record per image: `dataset, image_id, image_path, mask_path, group_id`. Note that the
ClinicDB `metadata.csv` points TIFF files at `TIFF/`, while the folder is `TIF/`; the
loader uses the PNG copies only.

## Usage *(planned)*

```sh
uv sync
uv run foldlink features data/cvc-clinicDB        # per-image box + image features
uv run foldlink train    data/cvc-clinicDB        # pairwise LightGBM, grouped CV
uv run foldlink scenes   data/cvc-colonDB -o scenes.csv
```

## Roadmap

Work packages, with dependencies after the arrow. WP1 and WP2 can run in parallel;
WP6–WP9 can run in any order once WP5 is done.

- [x] **WP0 – Data loading.** One loader for both datasets yielding
  `dataset, image_id, image_path, mask_path, group_id` (`sequence_id` for ClinicDB, none
  for ColonDB). Download script that fetches both into `data/`.
- [x] **WP1 – Box features** ← WP0. Connected components per mask; relative width,
  height, area, aspect ratio, centre, centre offset, box count. Defined behaviour for
  empty and multi-box masks. Cached with a provenance record.
- [ ] **WP2 – Image features** ← WP0. Perceptual hash, colour histogram, 32×32 grayscale
  thumbnail. Cached with a provenance record.
- [ ] **WP3 – Pairs and labels** ← WP1, WP2. Pair features over all ClinicDB pairs
  (~187k); positive when both frames share a `sequence_id`. Report class balance
  (~3 % positives expected).
- [ ] **WP4 – Pairwise LightGBM** ← WP3. `GroupKFold` by sequence; negative pairs that
  straddle a train/validation boundary are dropped. Out-of-fold predictions, PR-AUC,
  per-fold logging.
- [ ] **WP5 – Clustering** ← WP4. Connected components and average linkage, threshold
  tuned on out-of-fold predictions; ARI/NMI against `sequence_id`; `scenes.csv`.
- [ ] **WP6 – Ablation** ← WP5. Box-only vs. image-only vs. combined; comparison table and
  PR curves.
- [ ] **WP7 – ColonDB inference and audit** ← WP5. Contact sheets per predicted scene for
  visual review; check for duplicates across ClinicDB and ColonDB.
- [ ] **WP8 – Leak-size experiment** ← WP5. Segmentation model (small U-Net with a
  pretrained encoder) under a random vs. a scene-grouped split; Dice/IoU gap. Open
  question: whether ColonDB is held out as the final test set.
- [ ] **WP9 – CLI** ← WP5. `features`, `train`, `scenes` subcommands.
