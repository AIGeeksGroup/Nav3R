#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
runtime="$root/runtime"
cpl="$runtime/staging/objectnav_v187_v189_v191_cpl_20260901"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
panel="$cpl/selections/v187_cpl_val36_balanced66.json"
fresh="$cpl/selections/v191_cpl_fresh917.json"
full="$cpl/selections/full_val36_all_valid.json"
prereg="$cpl/protocol/preregistration_v187_v189_v191_cpl.json"
v187="${OBJECTNAV_V187_CPL_ROOT:-$runtime/objectnav_hm3d_v2/v187_cpl_val36_balanced66_r1_20260901}"
v189="${OBJECTNAV_V189_CPL_ROOT:-$runtime/objectnav_hm3d_v2/v189_cpl_val36_ablation66_r1_20260901}"
v191="${OBJECTNAV_V191_CPL_ROOT:-$runtime/objectnav_hm3d_v2/v191_cpl_full_val36_fresh917_full983_r1_20260901}"

adapter_sha=39650eb345273cb70ae827b91219573d3696d617a6480ea29b5afff3308b437b

audit_condition() {
  local run_root="$1" condition="$2" selection="$3" indices="$4" expected_files="$5"
  local mode policy
  policy=nav3r_zplusm_mtu3d
  mode="$condition"
  case "$condition" in
    baseline) policy=mtu3d_baseline; mode=none ;;
    correct) mode=none ;;
    coordinate) mode=pre_ptv3_axis_scramble ;;
    raw_rgbd) mode=raw_rgbd_ptv3 ;;
    ptv3_zero) mode=ptv3_backbone_zero ;;
  esac
  mapfile -t records < <(find "$run_root/$condition" -type f -name 'records_*.jsonl' | sort)
  # Infrastructure retries create immutable attempt files.  The exact identity
  # audit below is authoritative; require at least one file per pre-registered
  # shard and reject duplicate/missing identities in the chain auditor.
  test "${#records[@]}" -ge "$expected_files"
  audit_args=(--selection "$selection" --indices "$indices"
    --expected-control-mode "$mode"
    --expected-zplusm-rejection-state-policy reset_before_rotation_after_rejection
    --minimum-zplusm-acceptance 0.0 --expected-policy "$policy"
    --output "$run_root/${condition}_chain_audit.json")
  if [[ "$condition" != baseline ]]; then
    audit_args+=(--expected-adapter-kind candidate_local_v182
      --expected-adapter-sha256 "$adapter_sha"
      --allow-cpl-no-point-baseline-abstention)
    [[ "$condition" != raw_rgbd ]] && audit_args+=(--require-zplusm)
  fi
  video_args=()
  for record in "${records[@]}"; do
    audit_args+=(--record "$record")
    video_args+=(--record "$record")
  done
  "$python" "$cpl/code/scripts/audit_objectnav_v26_ggf_chain.py" "${audit_args[@]}"
  "$python" "$cpl/code/scripts/audit_navigation_videos_v30.py" \
    "${video_args[@]}" --output "$run_root/${condition}_video_audit.json"
}

for condition in baseline correct coordinate; do
  audit_condition "$v187" "$condition" "$panel" 0-65 4
done
for condition in raw_rgbd ptv3_zero semantic_zero semantic_shuffle wrong_scene_1 wrong_scene_2 wrong_scene_3; do
  audit_condition "$v189" "$condition" "$panel" 0-65 4
done
for condition in baseline correct raw_rgbd; do
  audit_condition "$v191" "$condition" "$fresh" 0-916 12
done

"$python" "$cpl/code/scripts/summarize_zplusm_runtime_v26.py" \
  --record "$v187/correct" --output "$v187/correct_zplusm_summary.json" \
  > "$v187/correct_zplusm_summary.stdout.json"
"$python" "$cpl/code/scripts/summarize_zplusm_runtime_v26.py" \
  --record "$v187/coordinate" --output "$v187/coordinate_zplusm_summary.json" \
  > "$v187/coordinate_zplusm_summary.stdout.json"
"$python" "$cpl/code/scripts/summarize_zplusm_runtime_v26.py" \
  --record "$v191/correct" --output "$v191/correct_zplusm_summary.json" \
  > "$v191/correct_zplusm_summary.stdout.json"

"$python" "$cpl/scripts/analyze_cpl66.py" \
  --main-root "$v187" --coordinate-root "$v187" --control-root "$v189" \
  --selection "$panel" --preregistration "$prereg" \
  --output "$v189/analysis_cpl66.json" > "$v189/analysis_cpl66.stdout.json"
cp "$v189/analysis_cpl66.json" "$v187/analysis_cpl66.json"

"$python" "$cpl/scripts/analyze_cpl983.py" \
  --new-root "$v191" --fresh-selection "$fresh" --full-selection "$full" \
  --prior-selection "$panel" --prior-main-root "$v187" \
  --prior-control-root "$v189" --preregistration "$prereg" \
  --output "$v191/analysis.json" > "$v191/analysis.stdout.json"

date -Is > "$v187/completed_at.txt"
date -Is > "$v189/completed_at.txt"
date -Is > "$v191/completed_at.txt"
printf 'ObjectNav v187_cpl/v189_cpl/v191_cpl finalization: PASS\n'
