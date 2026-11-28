#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
ranker_oof="$runtime/ptv3/objectnav_v50_candidate_token_ranker_oof5_three_seed_20260817/oof_three_seed_report.json"
smoke="$runtime/ptv3/objectnav_v52_mtu3d_ranker_bridge_smoke250_20260817/seed42/fold0/smoke_audit.json"
output_root="$runtime/ptv3/objectnav_v53_mtu3d_ranker_bridge_oof5_three_seed_20260817"
seeds=(42 123 777)

"$python" - "$ranker_oof" "$smoke" <<'PY'
import json, sys
for path in sys.argv[1:]:
    value = json.load(open(path, encoding="utf-8"))
    if value.get("status") != "pass":
        raise SystemExit(f"v53 prerequisite failed: {path}")
PY

mkdir -p "$output_root"
pids=()
job=0
for seed in "${seeds[@]}"; do
  for fold in $(seq 0 4); do
    gpu=$((3 + job % 5))
    output="$output_root/seed${seed}/fold${fold}"
    mkdir -p "$output"
    OBJECTNAV_V44_OUTPUT="$output" \
    OBJECTNAV_V44_STEPS=2000 \
    OBJECTNAV_V44_SELECTION_INTERVAL=250 \
    OBJECTNAV_V44_MAX_DECISIONS_PER_SCENE=5 \
    OBJECTNAV_V44_FOLD_COUNT=5 \
      bash "$code/scripts/run_train_mtu3d_ptv3_ranker_fusion_v44_h100.sh" \
        "$seed" "$gpu" "$fold" >"$output/train.log" 2>&1 &
    pids+=("$!")
    printf 'v44 seed=%s fold=%s gpu=%s pid=%s\n' "$seed" "$fold" "$gpu" "$!"
    job=$((job + 1))
  done
done

failure=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    failure=1
  fi
done
if [[ "$failure" -ne 0 ]]; then
  printf 'one or more v53 OOF bridge jobs failed\n' >&2
  exit 2
fi

"$python" "$code/scripts/aggregate_mtu3d_ptv3_ranker_fusion_v53_oof.py" \
  --root "$output_root" --seed 42 --seed 123 --seed 777 --fold-count 5 \
  --output "$output_root/oof_three_seed_report.json"
