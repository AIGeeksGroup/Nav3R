#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
capture="${OBJECTNAV_V43_CAPTURE_ROOT:-$runtime/objectnav_hm3d_v2/online_candidate_v43_mtu3d_official600_20260816}"
selection="${OBJECTNAV_V43_SELECTION:-$capture/train_selection30.json}"
shard_count="${OBJECTNAV_V43_SHARD_COUNT:-5}"
expected_per_shard="${OBJECTNAV_V43_EXPECTED_PER_SHARD:-120}"
expected_total="${OBJECTNAV_V43_EXPECTED_TOTAL:-600}"
label_output="$capture/teacher_labels_complete600.jsonl"

test -s "$selection"
records=()
labels=()
for ((shard=0; shard<shard_count; shard++)); do
  candidates=("$capture/shard${shard}"/records_*.jsonl)
  if [[ ${#candidates[@]} -ne 1 || ! -s "${candidates[0]}" ]]; then
    printf 'shard %s must contain exactly one non-empty record file\n' "$shard" >&2
    exit 2
  fi
  label="$capture/shard${shard}/teacher_labels.jsonl"
  test -s "$label"
  count="$(wc -l < "${candidates[0]}")"
  if [[ "$count" -ne "$expected_per_shard" ]]; then
    printf 'shard %s has %s records; expected %s\n' \
      "$shard" "$count" "$expected_per_shard" >&2
    exit 2
  fi
  records+=(--record "${candidates[0]}")
  labels+=(--label "$label")
done

"$python" "$code/scripts/merge_online_teacher_labels_v30.py" \
  --selection "$selection" \
  "${records[@]}" "${labels[@]}" \
  --expected-episode-count "$expected_total" \
  --expected-teacher-schema nav3r-objectnav-training-teacher/v26 \
  --expected-task objectnav \
  --output "$label_output" \
  --report "$capture/teacher_merge_report.json"

"$python" "$code/scripts/audit_online_candidate_cache_v26.py" \
  --label "$label_output" \
  "${records[@]}" \
  --cache-root "$capture/decision_caches" \
  --require-semantic-dim 768 \
  --output "$capture/cache_audit.json"

"$python" "$code/scripts/audit_online_semantic_binding_v51.py" \
  --label "$label_output" \
  --output "$capture/semantic_binding_audit.json" \
  --voxel-size-m 0.05 \
  --minimum-wrong-distance-m 0.50 \
  --maximum-pairs-per-transition 256 \
  --maximum-voxels-per-cache 2048 \
  --minimum-pair-count 1000 \
  --minimum-scene-count 30 \
  --minimum-same-median 0.50 \
  --minimum-median-gain 0.05

"$python" "$code/scripts/prepare_wrong_scene_bank_v30.py" \
  --input "$label_output" --task objectnav \
  --output "$capture/wrong_scene_bank_safe.jsonl" \
  --report "$capture/wrong_scene_bank_report.json"

"$python" "$code/scripts/analyze_online_zplusm_runtime_v30.py" \
  "${records[@]}" --policy mtu3d_baseline \
  --output "$capture/zplusm_quality_complete600.json"

printf 'ObjectNav v43 expanded train collection postprocess: PASS\n'
