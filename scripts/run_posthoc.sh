#!/usr/bin/env bash
# Post hoc segmentation runs on CVC-ClinicDB (foldlink.posthoc; "Post hoc analyses" in
# PROTOCOL.md), one after another. Needs `posthoc pairs` and `posthoc scenes` first.
# Finished runs are skipped, so the script can be restarted. Writes
# data/segmentation/posthoc/DONE.<stage> when every run of the stage finished without error.
#
#   scripts/run_posthoc.sh <stage> [groups...]
#
#   whole       whole-dataset scenes, 2 architectures x 3 seeds
#   sweep       recall sweep and variants, U-Net, 3 seeds
#   partitions  5 drawn fold assignments per split, U-Net, seed 0
#
# The groups (columns of data/scenes/posthoc_whole_cvc-clinicDB/scenes.csv, or random /
# sequence) default to the lists below; give them explicitly once `posthoc scenes` has
# shown which columns have enough scenes to form five folds.
#
#   setsid nohup scripts/run_posthoc.sh whole > data/segmentation/posthoc_whole.log 2>&1 < /dev/null &
set -u
stage=${1:?stage: whole, sweep or partitions}
shift
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
out=data/segmentation/posthoc
archs="unet_r34" seeds="0 1 2" partitions="-"
case "$stage" in
  whole)
    archs="unet_r34 deeplabv3p_r50"
    groups=${*:-foldlink_frozen foldlink_r95 histogram_r95 hdbscan_frozen} ;;
  sweep)
    groups=${*:-foldlink_r50 foldlink_r65 foldlink_r80 histogram_r50 histogram_r65 histogram_r80 foldlink_ari hdbscan_attached} ;;
  partitions)
    seeds="0" partitions="0 1 2 3 4"
    groups=${*:-random sequence foldlink_frozen foldlink_r80 hdbscan_frozen} ;;
  *) echo "unknown stage $stage" >&2; exit 2 ;;
esac
total=0
for _ in $seeds; do for _ in $archs; do for _ in $groups; do for _ in $partitions; do
  total=$((total + 1))
done; done; done; done
n=0 failed=0
for seed in $seeds; do
  for arch in $archs; do
    for group in $groups; do
      for partition in $partitions; do
        n=$((n + 1))
        name="cv_${group}" extra=""
        if [ "$partition" != "-" ]; then
          name="${name}_p${partition}" extra="--partition $partition"
        fi
        if [ -d "${out}/${arch}_s${seed}/${name}" ]; then
          echo "[run $n/$total] $(date -Is) skip ${arch} seed ${seed} ${name}: exists"
          continue
        fi
        echo "[run $n/$total] $(date -Is) start ${arch} seed ${seed} ${name}"
        # shellcheck disable=SC2086
        if nice -n 10 uv run --extra seg python -m foldlink.posthoc cv \
            --groups "$group" --arch "$arch" --seed "$seed" $extra; then
          echo "[run $n/$total] $(date -Is) done"
        else
          status=$?  # read before $(date) below resets it
          echo "[run $n/$total] $(date -Is) FAILED (exit $status)"
          failed=$((failed + 1))
        fi
      done
    done
  done
done
echo "[grid] $(date -Is) ${stage} finished: $failed failed"
if [ "$failed" -eq 0 ]; then
  touch "${out}/DONE.${stage}"
else
  exit 1
fi
