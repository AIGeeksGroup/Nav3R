#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
runtime="$root/runtime"
cpl="$runtime/staging/objectnav_v187_v189_v191_cpl_20260901"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
panel="$cpl/selections/v187_cpl_val36_balanced66.json"
prereg="$cpl/protocol/preregistration_v187_v189_v191_cpl.json"
v187="$runtime/objectnav_hm3d_v2/v187_cpl_val36_balanced66_r1_20260901"
v189="$runtime/objectnav_hm3d_v2/v189_cpl_val36_ablation66_r1_20260901"
adapter_sha=39650eb345273cb70ae827b91219573d3696d617a6480ea29b5afff3308b437b

audit_condition() {
  local run_root="$1" condition="$2" mode policy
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
  test "${#records[@]}" -ge 4
  audit_args=(--selection "$panel" --indices 0-65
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
  audit_condition "$v187" "$condition"
done
for condition in raw_rgbd ptv3_zero semantic_zero semantic_shuffle wrong_scene_1 wrong_scene_2 wrong_scene_3; do
  audit_condition "$v189" "$condition"
done

for condition in correct coordinate; do
  "$python" "$cpl/code/scripts/summarize_zplusm_runtime_v26.py" \
    --record "$v187/$condition" --output "$v187/${condition}_zplusm_summary.json" \
    > "$v187/${condition}_zplusm_summary.stdout.json"
done

"$python" "$cpl/scripts/analyze_cpl66.py" \
  --main-root "$v187" --coordinate-root "$v187" --control-root "$v189" \
  --selection "$panel" --preregistration "$prereg" \
  --output "$v189/analysis_cpl66.json" > "$v189/analysis_cpl66.stdout.json"
cp "$v189/analysis_cpl66.json" "$v187/analysis_cpl66.json"
date -Is > "$v187/mechanism66_completed_at.txt"
date -Is > "$v189/mechanism66_completed_at.txt"
printf 'ObjectNav cpl balanced66 mechanism controls finalization: PASS\n'

