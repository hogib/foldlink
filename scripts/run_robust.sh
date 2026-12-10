#!/usr/bin/env bash
# Robustness grid for the leakage experiment: 2 architectures x 3 seeds x 5 splits,
# 5-fold CV each, run one after another, on CVC-ClinicDB (default) or, after freeze-2,
# FAR-POLYP-SEG (protocol B). Finished runs are skipped, so the script can be restarted.
# Writes <out>/DONE when every run has finished without error.
#
#   setsid nohup scripts/run_robust.sh > data/segmentation/robust.log 2>&1 < /dev/null &
#   setsid nohup scripts/run_robust.sh far-polyp-seg > data/segmentation/robust_far.log 2>&1 < /dev/null &
set -u
dataset=${1:-cvc-clinicDB}
if [ "$dataset" = cvc-clinicDB ]; then out=data/segmentation/robust
else out=data/segmentation/robust_${dataset}; fi
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
total=30 n=0 failed=0
for seed in 0 1 2; do
  for arch in unet_r34 deeplabv3p_r50; do
    for split in random sequence scene histogram hdbscan; do
      n=$((n + 1))
      if [ -d "${out}/${arch}_s${seed}/cv_${split}" ]; then
        echo "[run $n/$total] $(date -Is) skip ${arch} seed ${seed} ${split}: exists"
        continue
      fi
      echo "[run $n/$total] $(date -Is) start ${arch} seed ${seed} ${split}"
      if nice -n 10 uv run --extra seg python -m foldlink.segment cv \
          --split "$split" --arch "$arch" --seed "$seed" --dataset "$dataset"; then
        echo "[run $n/$total] $(date -Is) done"
      else
        status=$?  # read before $(date) below resets it
        echo "[run $n/$total] $(date -Is) FAILED (exit $status)"
        failed=$((failed + 1))
      fi
    done
  done
done
echo "[grid] $(date -Is) ${dataset} finished: $failed failed"
if [ "$failed" -eq 0 ]; then
  touch "${out}/DONE"
fi
