#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
runtime="$root/runtime"
cpl="$runtime/staging/objectnav_v187_v189_v191_cpl_20260901"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
selection="$cpl/selections/v187_cpl_smoke2.json"
missing_tool="$cpl/scripts/cpl_missing_indices.py"
out="$runtime/objectnav_hm3d_v2/v187_v189_v191_cpl_smoke2_r4_20260901"

conditions=(baseline correct coordinate raw_rgbd ptv3_zero semantic_zero semantic_shuffle wrong_scene_1 wrong_scene_2 wrong_scene_3)
for condition in "${conditions[@]}"; do
  missing="$($python "$missing_tool" --selection "$selection" \
    --condition-root "$out/$condition" --indices 0-1 \
    --summary "$out/resume/${condition}_final_identity_audit.json")"
  test -z "$missing"

  mapfile -t records < <(find "$out/$condition" -type f -name 'records_*.jsonl' | sort)
  test "${#records[@]}" -ge 1
  mode="$condition"
  case "$condition" in
    baseline|correct) mode=none ;;
    coordinate) mode=pre_ptv3_axis_scramble ;;
    raw_rgbd) mode=raw_rgbd_ptv3 ;;
    ptv3_zero) mode=ptv3_backbone_zero ;;
  esac
  audit_args=(--selection "$selection" --indices 0-1 --expected-control-mode "$mode"
    --expected-zplusm-rejection-state-policy reset_before_rotation_after_rejection
    --minimum-zplusm-acceptance 0.0 --output "$out/${condition}_chain_audit.json")
  if [[ "$condition" == baseline ]]; then
    audit_args+=(--expected-policy mtu3d_baseline)
  else
    audit_args+=(--expected-policy nav3r_zplusm_mtu3d
      --expected-adapter-kind candidate_local_v182
      --expected-adapter-sha256 39650eb345273cb70ae827b91219573d3696d617a6480ea29b5afff3308b437b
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
    "${video_args[@]}" --output "$out/${condition}_video_audit.json"
done

"$python" "$cpl/scripts/audit_cpl_smoke.py" --root "$out" \
  --selection "$selection" --output "$out/smoke_audit.json"
date -Is > "$out/completed_at.txt"
printf 'ObjectNav v187/v189/v191 cpl smoke2 r4 recovered audit: PASS\n'
