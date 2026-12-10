# Evaluation protocol (registered before the freeze)

This document fixes every decision that touches the held-out test set **before** it is
used. The commit that contains it is tagged `freeze-…`; the code refuses to evaluate on
the held-out set unless HEAD carries such a tag. Nothing below may be changed after the
freeze without reporting the change and its reason.

## Data roles

| Dataset | Role |
|---|---|
| CVC-ClinicDB (612 images, 29 sequences) | All development: feature design, model fitting, threshold selection, segmentation cross-validation |
| CVC-ColonDB (380 images, no sequence ids) | Held-out external test set |

Before the freeze, ColonDB was used only to compute per-image features (WP1–WP3) and to
inspect mask component statistics in WP1, which informed the 0.1 % speckle threshold
together with ClinicDB. No model was applied to it and no result on it was inspected.

## 1. Frozen foldlink configuration

Chosen in advance, since the WP6 bootstrap could not distinguish the candidates:

- **Features:** the five image features only (difference and perceptual hash Hamming
  distances, RGB histogram L1 and Bhattacharyya, thumbnail correlation). Image-only
  scenes were purer at the recall floor (pair precision 0.435 vs. 0.354) and need no
  masks.
- **Classifier:** LightGBM trained on all ClinicDB pairs with nested-CV round selection
  (`data/models/pairwise_cvc-clinicDB_image/final.txt`).
- **Clustering:** average linkage, threshold **0.15** (the recall-floor deploy threshold:
  the strictest threshold keeping ≥ 95 % of same-sequence pairs together across all
  ClinicDB folds).
- ClinicDB scenes used in WP8 are the out-of-fold scenes of this configuration
  (`scene_average_recall95` in `data/scenes/pairwise_cvc-clinicDB_image/scenes.csv`).

## 2. Cross-dataset duplicate check

Before any external evaluation, every ColonDB image is compared with every ClinicDB image
using the frozen classifier. A ColonDB image whose highest same-scene probability to any
ClinicDB image is ≥ 0.15 is a **cross-dataset duplicate**.

- The **primary** external analysis excludes cross-dataset duplicates.
- A **sensitivity** analysis includes all 380 images.
- The number of flagged images is reported regardless.

## 3. Segmentation leakage experiment (WP8)

**Model and recipe (fixed):** U-Net with an ImageNet-pretrained ResNet-34 encoder;
inputs resized to 288 × 384; AdamW, learning rate 3e-4, weight decay 1e-4, cosine
schedule without warm-up; batch size 8; 40 epochs; loss BCE + soft Dice; augmentation
horizontal/vertical flips and brightness/contrast ± 10 %; bf16 autocast on GPU; seed 0.
No early stopping, no checkpoint selection, no tuning on validation data.

**Masks and metrics:** masks binarised at 127 (any channel), no component filtering.
Predictions thresholded at 0.5 after resizing the probability map to the native mask
resolution. Per-image Dice and IoU (both empty = 1), averaged over images.

**Cross-validation on ClinicDB:** 5 folds under three split types, each with the same
recipe:

| Split | Folds formed by |
|---|---|
| `random` | images, shuffled (seed 0) |
| `scene` | frozen foldlink scenes (`GroupKFold`) |
| `sequence` | true sequence ids (`GroupKFold`), the reference |

**Primary quantities:**

1. **Optimism of a split type:** its out-of-fold mean Dice minus that of the `sequence`
   split, with a 95 % interval from a paired bootstrap over sequences (2,000
   replicates). The hypothesis is that `random` is optimistic and `scene` is close to
   `sequence`.
2. **External performance:** mean Dice and IoU on ColonDB of one model trained on all of
   ClinicDB with the same recipe, with a 95 % interval from a bootstrap over the frozen
   ColonDB scenes (2,000 replicates), so near-duplicates within ColonDB do not overstate
   precision.
3. **Comparison:** each cross-validation estimate set against the external result.
   ColonDB also differs from ClinicDB in domain (resolution, acquisition), so the
   external gap is not attributed to leakage alone; the within-ClinicDB optimism in (1)
   is the leakage measure.

**Reporting:** all three split types, both external analyses and all intervals are
reported, whatever their direction.

## 4. Order of operations after the freeze

1. `python -m foldlink.infer --dataset cvc-colonDB` (scenes and cross-dataset duplicates)
2. `python -m foldlink.segment external --dataset cvc-colonDB`
3. Report.

## Post-freeze notes (added after the evaluation; decisions above unchanged)

1. **Cross-dataset duplicate rule.** The rule in section 2 flagged 277 of 380 ColonDB
   images. A visual audit of the highest-scoring pairs (probability 0.73–0.77, none
   higher) found no duplicates: the pairwise classifier, trained on pairs within
   ClinicDB, is not calibrated for pairs across datasets, and the maximum over 612
   comparisons amplifies this. Both registered analyses are reported; the all-images
   analysis is the more meaningful one.
2. **Training logs.** The full WP8 runs (`cv` for all three splits, `final`, `compare`)
   were launched with an erroneous shell redirection that discarded their per-step log.
   Their outputs and provenance records (commit `5b944d9`, tag `freeze-1`, clean tree)
   are unaffected; the smoke-test log shows the per-step format.

---

# Freeze 2: FAR-POLYP-SEG (registered before the freeze, tag `freeze-2`)

CVC-ColonDB was evaluated under freeze 1 and is no longer a test set. This part fixes
every decision about a second held-out set before any of its images is opened. Sections
1–4 above are unchanged. `load_dataset` refuses FAR-POLYP-SEG unless HEAD carries
`freeze-2` or later (`foldlink.freeze`); `freeze-1` cannot unlock it.

## Data

FAR-POLYP-SEG (Lalinia et al. 2026; Zenodo 10.5281/zenodo.20284781, CC BY 4.0;
`Dataset.zip`, MD5 `300e09ef379f969a75e8dfa45d64a3cd`). Before the freeze it was
downloaded and only its file list and README were read: 455 patients, 7,749 healthy
frames, and 432 polyp frames with masks from 187 patients, as in the dataset paper.

- **Used:** the 432 polyp frames with their masks (`Patient<N>/Polyp`,
  `Patient<N>/BinaryMask`), grouped by patient. Healthy frames are not used.
- **Masks** binarised at 127 (any channel), as for ClinicDB. Frames (572 × 470,
  672 × 480, 720 × 480) are resized to the network input of 288 × 384 without cropping;
  Dice and IoU are computed at the native mask resolution.
- **Visits.** Each file name starts with what reads as a date (`YYYY-MM-DD…`, Solar
  Hijri). Of the 187 patients, 39 have polyp frames from more than one date, up to 28
  months apart, although the dataset paper describes one procedure per patient. Patient
  groups are therefore at least as coarse as recordings. Visits (patient × date) are a
  secondary reference for scene recovery only.

## A. Transfer of scene recovery (`foldlink.transfer`)

Every method is fixed on ClinicDB and applied once to all 432 frames:

| Method | Setting (from ClinicDB) |
|---|---|
| foldlink | frozen configuration of section 1: image features, final classifier, average linkage, threshold 0.15 |
| histogram | Bhattacharyya similarity, average linkage, threshold 0.876 (recall-floor deploy) |
| pHash | 1 − Hamming/64, average linkage, threshold 0.594 (recall-floor deploy) |
| DINOv2 | cosine of ViT-S/14 embeddings, average linkage, threshold 0.617 (recall-floor deploy) |
| HDBSCAN | DINOv2 distances, `min_cluster_size` 3 (best mean ARI over all ClinicDB folds) |

**Scores:** pair recall (primary: the share of same-patient pairs kept in one scene),
pair precision and ARI against the patients, with 95 % intervals from a bootstrap over
patients (2,000 replicates) and paired differences from foldlink. Secondary: the same
against visits. A patient may have several polyps and several visits, so recall against
patients understates recall against scenes; the report says so.

## B. Leakage within FAR (`scripts/run_robust.sh far-polyp-seg`)

The ClinicDB robustness grid, unchanged: U-Net/ResNet-34 and DeepLabV3+/ResNet-50, the
recipe of section 3, seeds 0–2 (folds fixed, seeds vary the training only), 5-fold CV
under five splits: `random` (images, shuffled with seed 0), `sequence` (patients,
`GroupKFold`; the reference), and `scene`, `histogram`, `hdbscan` (`GroupKFold` over the
scenes of A).

**Primary quantity:** per architecture, each split's mean Dice minus that of the patient
split, per image averaged over seeds, with a 95 % interval from a paired bootstrap over
patients (`segment robust-compare --dataset far-polyp-seg`). Per-seed estimates are
reported alongside.

## C. External test (secondary)

The frozen WP8 model (`data/segmentation/final/model.pt`, trained on all ClinicDB) on
the 432 frames: mean Dice and IoU with a 95 % interval from a bootstrap over patients.
No cross-dataset duplicate rule: the one of section 2 failed on ColonDB (post-freeze
note 1), and FAR's centre and years make overlap with ClinicDB implausible.

## Reporting and order of operations

Everything above is reported whatever its direction; nothing is selected or retuned on
FAR. After the freeze:

1. Extract `Dataset.zip` to `data/far-polyp-seg/`.
2. `uv run python -m foldlink.images far-polyp-seg`
3. `uv run --extra seg python -m foldlink.baselines embed --dataset far-polyp-seg`
4. `uv run python -m foldlink.transfer --dataset far-polyp-seg` (A)
5. `scripts/run_robust.sh far-polyp-seg`, then `segment robust-compare --dataset far-polyp-seg` (B)
6. `uv run --extra seg python -m foldlink.segment external --dataset far-polyp-seg` (C)

The pipeline was run end to end once before the freeze on synthetic images in FAR's
folder layout (a scratch copy of the repository), to catch integration errors; no FAR
image was used.

## Post-freeze notes, freeze 2 (added after the evaluation began; decisions above unchanged)

1. **Separate checkout for B.** The FAR grid (B) ran on the GPU host from a separate
   checkout at the `freeze-2` commit (`4946478`, clean tree), started automatically
   after the ClinicDB robustness grid had finished, so that all ClinicDB runs share
   one commit (`c28ae0b`) and the two grids never shared the GPU. It contained only
   the FAR polyp frames and masks and the scenes of analysis A.
2. **Provenance failure in 12 runs of B.** The `random` and `sequence` runs (both
   architectures, seeds 0–2) trained to completion and then failed while writing their
   provenance record: for splits without scenes, `segment cv` lists the ClinicDB scene
   file (`data/scenes/pairwise_cvc-clinicDB_image/scenes.csv`) as an input, and that
   file was not in the FAR checkout. The pre-freeze dry run did not catch this because
   its scratch copy contained the file and smoke-tested only the `scene` split. The
   code was not changed after the freeze: the file was copied into the FAR checkout,
   the 12 incomplete run folders were archived unread
   (`data/archive/far_partial_provenance_bug/` on the GPU host), and the 12 runs were
   repeated from the same commit. Their provenance lists the ClinicDB scene file as an
   input that these splits do not use. The runner's message `FAILED (exit 0)` is a
   reporting error in `scripts/run_robust.sh` (`$(date)` on the same line reset `$?`
   before it was read; fixed in a later commit); the failures were real.
3. **Visit grouping.** The secondary reference of analysis A, patient × leading date of
   the file name, rests on reading that field as a Solar Hijri date. The dataset paper,
   read in full after the freeze, states that released file names are deterministic
   identifiers, that timestamps were removed, and that acquisition ran from February to
   December 2025, whereas most of these fields would fall earlier. The field is
   therefore probably not an acquisition date. The analysis is reported as registered
   and flagged as resting on an unverified reading; its results match those against
   patients.

# Post hoc analyses on ClinicDB (written 2026-12-10, after both freezes; `foldlink.posthoc`)

Not registered. They answer a weakness of section 1 found on review and are reported as
post hoc next to the registered results, which stay as they are.

**Why.** The registered ClinicDB scenes are clustered inside each outer fold, and those
folds are the folds of the sequence split: no scene can join sequences of two folds, and
each clustering sees about 120 images of about 6 sequences. Without sequence ids the
whole dataset has to be clustered at once.

**What was known when this was written.** No post hoc segmentation run and no
leave-two-folds-out model existed. A dry run of the whole-dataset clustering for the
histogram similarity and HDBSCAN (no output written) had shown that the histogram scenes
collapse at whole-dataset scale: 4 scenes at the frozen threshold 0.876, and 5 scenes
(largest 394 of 612 images, pair precision 0.065) at 95 % pair recall.

1. **Cross-fold pairs** (`posthoc pairs`): for each pair of outer folds, a classifier
   with the frozen settings, trained on the within-fold pairs of the other three folds,
   scores the pairs between the two; within-fold pairs keep their registered
   out-of-fold probability.
2. **Whole-dataset scenes** (`posthoc scenes`): average linkage over all 612 images for
   foldlink and the histogram at the frozen thresholds, at the strictest cuts keeping
   50, 65, 80, 90, 95 and 99 % of same-sequence pairs together and at the best ARI
   (all chosen in sample, with every sequence id); HDBSCAN on DINOv2 with the frozen
   `min_cluster_size`, and the same with noise frames moved to their nearest scene.
   Scene sizes, fold sizes and the leakage each split leaves are written with them.
3. **Segmentation** (`scripts/run_posthoc.sh`): the recipe and scoring of section 3,
   unchanged. Single runs use `GroupKFold` and are compared with the registered
   sequence-split runs of the same architecture and seed (bootstrap over sequences).
   Repeated partitions draw five fold assignments per split (seeds 0–4), the sequence
   split included; their intervals resample partitions and sequences.
4. **Equivalence margin, fixed before any of these runs:** a split counts as free of
   optimism only if its 95 % interval lies within ±0.03 Dice of the sequence split. An
   interval that merely includes zero is reported as inconclusive.
5. **Label budget** (`posthoc budget`): the cut is chosen as the strictest one keeping
   95 % of the same-sequence pairs of k = 2, 3, 5, 10 labelled sequences together
   (500 random draws each) and scored on the remaining sequences.
