#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
output="${OBJECTNAV_V31_OOF_ROOT:-$root/runtime/ptv3/objectnav_v31_token_attention_oof5_20260816}"
steps="${OBJECTNAV_V31_OOF_STEPS:-600}"
seed="${OBJECTNAV_V31_OOF_SEED:-42}"
gpus=(3 4 5 6 7)

mkdir -p "$output/logs"
pids=()
for fold in 0 1 2 3 4; do
  gpu="${gpus[$fold]}"
  if [[ -n "$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^$/d')" ]]; then
    printf 'GPU %s became occupied before OOF fold %s launch\n' "$gpu" "$fold" >&2
    exit 1
  fi
  fold_root="$output/fold${fold}"
  mkdir -p "$fold_root"
  OBJECTNAV_V31_TRAIN_ROOT="$fold_root" \
  OBJECTNAV_V31_TRAIN_STEPS="$steps" \
  OBJECTNAV_V31_FOLD_COUNT=5 \
  OBJECTNAV_V31_FOLD_INDEX="$fold" \
  OBJECTNAV_V31_SKIP_FINAL_TRAINING_METRICS=1 \
    bash "$code/scripts/run_train_online_candidate_v31_ggf_h100.sh" \
      "$seed" "$gpu" >"$output/logs/fold${fold}.log" 2>&1 &
  pids+=("$!")
done

status=0
for index in 0 1 2 3 4; do
  if ! wait "${pids[$index]}"; then
    printf 'OOF fold %s failed\n' "$index" >&2
    status=1
  fi
done
if [[ "$status" != 0 ]]; then
  exit "$status"
fi

python_bin="$root/runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
"$python_bin" - "$output" "$seed" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
seed = int(sys.argv[2])
external_scenes = set()
for fold in range(5):
    report_path = root / f"fold{fold}" / f"seed{seed}" / "training_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    protocol = report["split_audit"]["oof_protocol"]
    assert protocol["fold_index"] == fold
    assert report["external_metrics"] is not None
    assert not report["external_metrics_used_for_optimization_or_checkpoint_selection"]
    scenes = set(report["split_audit"]["external_scenes"])
    assert external_scenes.isdisjoint(scenes)
    external_scenes.update(scenes)
assert len(external_scenes) == 120
(root / "all_folds_complete.json").write_text(
    json.dumps(
        {
            "schema": "nav3r-objectnav-v31-token-attention-oof5-launch/v1",
            "status": "complete",
            "fold_count": 5,
            "external_scene_count": len(external_scenes),
            "external_scene_overlap_count": 0,
            "seed": seed,
        },
        ensure_ascii=False,
        indent=2,
    )
    + "\n",
    encoding="utf-8",
)
PY

printf 'ObjectNav v31 full-token five-fold OOF: COMPLETE\n'
