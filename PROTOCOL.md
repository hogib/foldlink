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
