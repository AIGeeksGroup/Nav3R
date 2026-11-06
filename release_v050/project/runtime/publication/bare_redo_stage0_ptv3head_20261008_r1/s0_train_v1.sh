#!/usr/bin/env bash
# Stage 0 step 3: the UNCHANGED trainer f3_head_fusion_train_v1c.py (byte-identical copy, sha256 41be8421...) with the
# deployed s_q_mlp arguments EXCEPT --inputs qfeat+logit+ptv3 (PREREG_STAGE0_PTV3HEAD_ZH.md section 4):
# --hidden 256 --epochs 40 --lr 1e-3 --wd 1e-3, strict labels, seeds given; one process per seed, in parallel.
# Env: VARIANT=sonata|s1|sonata_shuf|s1_shuf  SEEDS="42 123 777"  GPU=5  MIN_FREE_MIB=8192
# Runs: runs/p_<VARIANT>_s<seed>/ (best_head.pt, result.json, train.log, launch.json).  Refuses to overwrite.
set -euo pipefail
PKG="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
R=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime
PY="$R/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
TRAINER="$PKG/f3_head_fusion_train_v1c.py"
TRAINER_SHA=41be8421a4cb90df5720c036c5f75773acc5239748da0ee1d867713400f436f2
STRICT=$R/publication/bare_redo_head_20261007_r1/strict_labels/strict_positives.json
STRICT_SHA=714473e86fe551ec39ed361bf704185c1bfa2bb6abbaa365c08a49a099385769
VARIANT="${VARIANT:?set VARIANT}"; SEEDS="${SEEDS:-42 123 777}"; GPU="${GPU:-5}"; MIN_FREE_MIB="${MIN_FREE_MIB:-8192}"
TI="$PKG/trainer_inputs"; PACKED="$TI/packed_$VARIANT"; FC="$TI/frozen_features.pt"
echo "$TRAINER_SHA  $TRAINER" | sha256sum -c - >/dev/null || { echo "trainer sha mismatch" >&2; exit 2; }
echo "$STRICT_SHA  $STRICT" | sha256sum -c - >/dev/null || { echo "strict sha mismatch" >&2; exit 2; }
[ -f "$FC" ] && [ -f "$PACKED/pack_00.pt" ] || { echo "missing inputs" >&2; exit 2; }
[ "$(ls "$PACKED"/pack_*.pt | wc -l)" = 1 ] || { echo "expected one pack" >&2; exit 2; }
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU" | tr -d ' ')
[ "$free" -ge "$MIN_FREE_MIB" ] || { echo "GPU $GPU free ${free} MiB < $MIN_FREE_MIB" >&2; exit 2; }
mkdir -p "$PKG/runs"
pack_sha=$(sha256sum "$PACKED/pack_00.pt" | cut -d' ' -f1); fc_sha=$(sha256sum "$FC" | cut -d' ' -f1)
pids=()
for s in $SEEDS; do
  run="$PKG/runs/p_${VARIANT}_s$s"
  [ -e "$run" ] && { echo "refusing to overwrite $run" >&2; exit 2; }
  mkdir -p "$run"
  echo "{\"started\": \"$(date -u +%FT%TZ)\", \"gpu\": \"$GPU\", \"variant\": \"$VARIANT\", \"inputs\": \"qfeat+logit+ptv3\", \"epochs\": 40, \"seed\": $s, \"trainer_sha256\": \"$TRAINER_SHA\", \"strict_sha256\": \"$STRICT_SHA\", \"pack\": \"$PACKED/pack_00.pt\", \"pack_sha256\": \"$pack_sha\", \"feature_cache_sha256\": \"$fc_sha\"}" > "$run/launch.json"
  env CUDA_VISIBLE_DEVICES="$GPU" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 "$PY" "$TRAINER" \
    --packed "$PACKED" --out "$run" --inputs qfeat+logit+ptv3 --hidden 256 --epochs 40 --lr 1e-3 --wd 1e-3 --seed "$s" \
    --feature-cache "$FC" --positives-json "$STRICT" > "$run/train.log" 2>&1 &
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
for s in $SEEDS; do
  run="$PKG/runs/p_${VARIANT}_s$s"
  grep -q "missing keys 0 " "$run/train.log" || { echo "seed $s: strict labels did not cover every row" >&2; rc=1; }
  [ -f "$run/result.json" ] && [ -f "$run/best_head.pt" ] || { echo "seed $s: no result" >&2; rc=1; }
done
echo "exit $rc $(date -u +%FT%TZ)"
exit $rc
