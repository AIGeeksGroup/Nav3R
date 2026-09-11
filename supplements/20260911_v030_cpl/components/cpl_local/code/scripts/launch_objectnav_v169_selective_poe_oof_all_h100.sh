#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="${OBJECTNAV_V169_CODE:-$root/runtime/staging/v169_selective_poe_20260820}"
controller="$root/runtime/ptv3/objectnav_v169_selective_poe_oof_controller_20260820"
mkdir -p "$controller"
cp "$code/runtime_v169_preregistration.json" "$controller/preregistration.json"
cp "$code/v169_fusion_preregistration_zh.md" "$controller/v169_fusion_preregistration_zh.md"

# Four independent jobs per 80GB card fit the measured adapter footprint.
# Seeds/folds/hyperparameters remain exactly those in the preregistration.
seeds=(42 123 777)
folds=(0 1 2 3 4)
gpus=(4 5 6 7)
index=0
status_file="$controller/launcher_status.tsv"
printf 'seed\tfold\tgpu\tpid\tlog\n' >"$status_file"
for seed in "${seeds[@]}"; do
  for fold in "${folds[@]}"; do
    gpu="${gpus[$((index % ${#gpus[@]}))]}"
    log="$controller/seed${seed}_fold${fold}_gpu${gpu}.log"
    nohup env OBJECTNAV_V169_CODE="$code" \
      bash "$code/scripts/launch_objectnav_v169_selective_poe_oof_pipeline_h100.sh" \
      "$seed" "$fold" "$gpu" >"$log" 2>&1 &
    pid=$!
    printf '%s\t%s\t%s\t%s\t%s\n' \
      "$seed" "$fold" "$gpu" "$pid" "$log" >>"$status_file"
    index=$((index + 1))
  done
done

printf 'started %s v169 OOF pipelines on GPU4-7\n' "$index"
