# foldlink

Group repeated and near-identical images in medical imaging datasets into **scenes**,
so that train/test splits keep every scene on one side and do not leak.

> **Status:** early. Datasets download; nothing below the *Data* section is implemented
> yet. Sections marked *(planned)* describe the intended design.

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

`src/foldlink/main.py` currently downloads ColonDB only; ClinicDB was fetched by hand.

## Usage *(planned)*

```sh
uv sync
uv run foldlink features data/cvc-clinicDB        # per-image box + image features
uv run foldlink train    data/cvc-clinicDB        # pairwise LightGBM, grouped CV
uv run foldlink scenes   data/cvc-colonDB -o scenes.csv
```

## Roadmap

- [x] Download datasets
- [ ] Box feature extraction from masks
- [ ] Image feature extraction
- [ ] Pair construction and labels from `sequence_id`
- [ ] LightGBM pairwise model with grouped CV
- [ ] Graph clustering and threshold tuning
- [ ] Ablation: box-only vs. image-only vs. combined
- [ ] Leak-size experiment with a segmentation model
- [ ] CLI
