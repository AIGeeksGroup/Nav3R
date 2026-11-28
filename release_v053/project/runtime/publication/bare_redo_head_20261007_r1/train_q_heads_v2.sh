#!/usr/bin/env bash
# REDO identity head v2 (2026-10-07), step 3b: run the UNCHANGED trainer f3_head_fusion_train_v1c.py (byte-identical copy,
# sha256 41be8421...) with the deployed s_q_mlp arguments (--inputs qfeat+logit --hidden 256 --epochs 40 --lr 1e-3
# --wd 1e-3), seeds 42 / 123 / 777, strict labels, on the v2 trainer inputs (export_trainer_inputs_v2.py).
# Family fixed in advance to s_q_mlp (audit M1: no family grid re-selection).
#
# Env overrides (defaults = production):
#   TI=<pkg>/trainer_inputs  STRICT=<pkg>/strict_labels/strict_positives.json  OUT=<pkg>/runs_strict
#   SEEDS="42 123 777"  EPOCHS=40 (dry runs only may lower it)  GPU=5 | cpu  (GPUs 4/6/7 are refused: habitat capture)
#   PARALLEL=1 (seeds run concurrently)  MIN_FREE_MIB=8192 (GPU free-memory check before launch)
# Usage: bash train_q_heads_v2.sh
set -euo pipefail
PKG="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
R=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime
PY="$R/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
TRAINER="$PKG/f3_head_fusion_train_v1c.py"
TRAINER_SHA=41be8421a4cb90df5720c036c5f75773acc5239748da0ee1d867713400f436f2
TI="${TI:-$PKG/trainer_inputs}"
STRICT="${STRICT:-$PKG/strict_labels/strict_positives.json}"
OUT="${OUT:-$PKG/runs_strict}"
SEEDS="${SEEDS:-42 123 777}"
EPOCHS="${EPOCHS:-40}"
GPU="${GPU:-5}"
PARALLEL="${PARALLEL:-1}"
MIN_FREE_MIB="${MIN_FREE_MIB:-8192}"

echo "$TRAINER_SHA  $TRAINER" | sha256sum -c - >/dev/null || { echo "trainer sha mismatch" >&2; exit 2; }
[ -f "$TI/frozen_features.pt" ] && [ -f "$TI/packed/pack_00.pt" ] && [ -f "$STRICT" ] || { echo "missing inputs under $TI / $STRICT" >&2; exit 2; }
[ "$(ls "$TI"/packed/pack_*.pt | wc -l)" = 1 ] || { echo "expected exactly one pack_*.pt in $TI/packed" >&2; exit 2; }
if [ "$GPU" = cpu ]; then
  CVD=""
else
  case "$GPU" in 4|6|7) echo "GPU $GPU is reserved for the habitat capture" >&2; exit 2;; esac
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU" | tr -d ' ')
  [ "$free" -ge "$MIN_FREE_MIB" ] || { echo "GPU $GPU free ${free} MiB < $MIN_FREE_MIB" >&2; exit 2; }
  CVD="$GPU"
fi
mkdir -p "$OUT"
pids=()
for s in $SEEDS; do
  run="$OUT/s_q_mlp_s$s"
  [ -e "$run" ] && { echo "refusing to overwrite $run" >&2; exit 2; }
  mkdir -p "$run"
  echo "{\"started\": \"$(date -u +%FT%TZ)\", \"gpu\": \"$GPU\", \"epochs\": $EPOCHS, \"seed\": $s, \"trainer_sha256\": \"$TRAINER_SHA\", \"python\": \"$PY\", \"ti\": \"$TI\", \"strict\": \"$STRICT\", \"strict_sha256\": \"$(sha256sum "$STRICT" | cut -d' ' -f1)\", \"feature_cache_sha256\": \"$(sha256sum "$TI/frozen_features.pt" | cut -d' ' -f1)\", \"pack_sha256\": \"$(sha256sum "$TI/packed/pack_00.pt" | cut -d' ' -f1)\"}" > "$run/launch_v2.json"
  cmd=(env CUDA_VISIBLE_DEVICES="$CVD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 "$PY" "$TRAINER"
       --packed "$TI/packed" --out "$run" --inputs qfeat+logit --hidden 256 --epochs "$EPOCHS" --lr 1e-3 --wd 1e-3 --seed "$s"
       --feature-cache "$TI/frozen_features.pt" --positives-json "$STRICT")
  if [ "$PARALLEL" = 1 ]; then
    "${cmd[@]}" > "$run/train.log" 2>&1 &
    pids+=($!)
  else
    "${cmd[@]}" > "$run/train.log" 2>&1
  fi
done
rc=0
for p in "${pids[@]:-}"; do [ -n "$p" ] && { wait "$p" || rc=1; }; done
for s in $SEEDS; do
  run="$OUT/s_q_mlp_s$s"
  grep -q "missing keys 0 " "$run/train.log" || { echo "seed $s: strict labels did not cover every row (see train.log)" >&2; rc=1; }
  [ -f "$run/result.json" ] && [ -f "$run/best_head.pt" ] || { echo "seed $s: no result" >&2; rc=1; }
done
exit $rc
