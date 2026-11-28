#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
capture="$runtime/objectnav_hm3d_v2/online_candidate_v49_rotation_reset_official600_15way_20260817"
smoke="$runtime/ptv3/objectnav_v49_candidate_token_ranker_smoke250_20260817/seed42/smoke_audit.json"
output_root="$runtime/ptv3/objectnav_v50_candidate_token_ranker_oof5_three_seed_20260817"
seeds=(42 123 777)

python="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
"$python" - "$smoke" <<'PY'
import json, sys
value = json.load(open(sys.argv[1], encoding="utf-8"))
if value.get("status") != "pass":
    raise SystemExit("v49 short point-ranker smoke gate did not pass")
PY

mkdir -p "$output_root"
pids=()
job=0
for seed in "${seeds[@]}"; do
  for fold in $(seq 0 4); do
    gpu=$((3 + job % 5))
    output="$output_root/seed${seed}/fold${fold}"
    mkdir -p "$output"
    OBJECTNAV_V43_CAPTURE_ROOT="$capture" \
    OBJECTNAV_V43_RANKER_OUTPUT="$output" \
    OBJECTNAV_V43_RANKER_STEPS=3000 \
    OBJECTNAV_V43_RANKER_SELECTION_INTERVAL=250 \
    OBJECTNAV_V43_RANKER_MAX_DECISIONS_PER_SCENE=50 \
    OBJECTNAV_V43_RANKER_FOLD_COUNT=5 \
    OBJECTNAV_V43_RANKER_FOLD_INDEX="$fold" \
      bash "$code/scripts/run_train_ptv3_candidate_token_ranker_v43_h100.sh" \
        "$seed" "$gpu" >"$output/train.log" 2>&1 &
    pids+=("$!")
    printf 'seed=%s fold=%s gpu=%s pid=%s\n' "$seed" "$fold" "$gpu" "$!"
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
  printf 'one or more v50 OOF ranker jobs failed\n' >&2
  exit 2
fi

"$python" "$code/scripts/aggregate_ptv3_candidate_ranker_v50_oof.py" \
  --root "$output_root" --seed 42 --seed 123 --seed 777 --fold-count 5 \
  --output "$output_root/oof_three_seed_report.json"
