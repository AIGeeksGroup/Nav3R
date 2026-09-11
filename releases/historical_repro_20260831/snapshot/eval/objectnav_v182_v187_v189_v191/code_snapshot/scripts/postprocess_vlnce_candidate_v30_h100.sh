#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="${VLNCE_CODE_ROOT:-$root/code}"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
exp="${VLNCE_EXP_ROOT:-$runtime/vlnce/nav3r_v30_20260816}"
capture="${VLNCE_V30_CAPTURE_ROOT:-$exp/train_capture}"
selection="${VLNCE_TRAIN_SELECTION:-$exp/train_selection180.json}"
expected_per_shard="${VLNCE_V30_EXPECTED_PER_SHARD:-36}"
shard_count="${VLNCE_V30_SHARD_COUNT:-5}"
episode_count="${VLNCE_V30_EPISODE_COUNT:-180}"

test -s "$selection"
records=()
labels=()
for ((shard=0; shard<shard_count; shard++)); do
  out="$exp/train_mtu3d_baseline_shard${shard}"
  candidates=("$out"/records_*.jsonl)
  if [[ ${#candidates[@]} -ne 1 || ! -s "${candidates[0]}" ]]; then
    printf 'VLN-CE shard %s must contain exactly one non-empty record file\n' "$shard" >&2
    exit 2
  fi
  label="$out/teacher_labels.jsonl"
  test -s "$label"
  count="$(wc -l < "${candidates[0]}")"
  if [[ "$count" -ne "$expected_per_shard" ]]; then
    printf 'VLN-CE shard %s has %s records; expected %s\n' \
      "$shard" "$count" "$expected_per_shard" >&2
    exit 2
  fi
  records+=(--record "${candidates[0]}")
  labels+=(--label "$label")
done

"$python" "$code/scripts/merge_online_teacher_labels_v30.py" \
  --selection "$selection" \
  "${records[@]}" "${labels[@]}" \
  --expected-episode-count "$episode_count" \
  --expected-teacher-schema nav3r-vlnce-training-teacher/v30 \
  --expected-task vlnce \
  --output "$capture/teacher_labels_complete180.jsonl" \
  --report "$capture/teacher_merge_report.json"

semantic_coverage_args=()
if [[ "${VLNCE_ALLOW_EMPTY_SEMANTIC_DECISIONS:-0}" == "1" ]]; then
  semantic_coverage_args+=(
    --allow-empty-semantic-decisions
    --minimum-semantic-decision-coverage-rate
    "${VLNCE_MINIMUM_SEMANTIC_DECISION_COVERAGE_RATE:-1.0}"
  )
fi

"$python" "$code/scripts/audit_online_candidate_cache_v26.py" \
  --label "$capture/teacher_labels_complete180.jsonl" \
  "${records[@]}" \
  --cache-root "$capture/decision_caches" \
  --require-semantic-dim 768 \
  --require-frozen-mtu3d-goal-dim 768 \
  "${semantic_coverage_args[@]}" \
  --output "$capture/cache_audit.json"

"$python" "$code/scripts/audit_online_semantic_binding_v51.py" \
  --label "$capture/teacher_labels_complete180.jsonl" --task vlnce \
  --output "$capture/semantic_binding_audit.json" \
  --voxel-size-m 0.05 --minimum-wrong-distance-m 0.50 \
  --maximum-pairs-per-transition 256 --maximum-voxels-per-cache 2048 \
  --minimum-pair-count 1000 --minimum-scene-count 30 \
  --minimum-same-median 0.50 --minimum-median-gain 0.05

"$python" "$code/scripts/prepare_wrong_scene_bank_v30.py" \
  --input "$capture/teacher_labels_complete180.jsonl" --task vlnce \
  --output "$capture/wrong_scene_bank_safe.jsonl" \
  --report "$capture/wrong_scene_bank_report.json"

"$python" "$code/scripts/analyze_online_zplusm_runtime_v30.py" \
  "${records[@]}" --policy mtu3d_baseline \
  --output "$capture/zplusm_quality_complete180.json"

"$python" "$code/scripts/audit_vlnce_v30_ggf_chain.py" \
  --selection "$selection" "${records[@]}" \
  --expected-policy mtu3d_baseline --expected-control-mode none \
  --expected-zplusm-rejection-state-policy \
    reset_before_rotation_after_rejection \
  --output "$capture/training_chain_audit.json"

# Every analyzer writes its scientific gate result into JSON.  A successful
# Python exit only proves that the audit ran; it must not be confused with a
# passed audit (in particular, analyze_online_zplusm_runtime_v30.py records a
# failed quality gate without raising).  Validate all persisted statuses
# before emitting the aggregate PASS marker.
"$python" - "$capture" <<'PY'
import json
import sys
from pathlib import Path

capture = Path(sys.argv[1])
expected = {
    "teacher_merge_report.json": {"pass"},
    "cache_audit.json": {"pass"},
    "semantic_binding_audit.json": {"pass"},
    "wrong_scene_bank_report.json": {"pass"},
    "zplusm_quality_complete180.json": {"pass"},
    "training_chain_audit.json": {"pass", "passed"},
}
failures = []
for name, accepted in expected.items():
    path = capture / name
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        failures.append(f"{name}: unreadable ({exc})")
        continue
    status = str(payload.get("status", "")).strip().lower()
    if status not in accepted:
        failures.append(f"{name}: status={status or '<missing>'}")

if failures:
    raise SystemExit(
        "VLN-CE collection postprocess gate failed:\n  - "
        + "\n  - ".join(failures)
    )
PY

printf 'VLN-CE v30 collection postprocess: PASS\n'
