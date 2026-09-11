#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
runtime="$root/runtime"
cpl="$runtime/staging/objectnav_v187_v189_v191_cpl_20260901"
selection="$cpl/selections/v187_cpl_smoke2.json"
prereg="$cpl/protocol/preregistration_v187_v189_v191_cpl.json"
resume="$cpl/scripts/run_cpl_condition_resume.sh"
out="${OBJECTNAV_CPL_SMOKE_ROOT:-$runtime/objectnav_hm3d_v2/v187_v189_v191_cpl_smoke2_r4_20260901}"

test ! -e "$out"
for path in "$selection" "$prereg" "$resume"; do test -s "$path"; done
mkdir -p "$out/logs"
cp "$selection" "$out/selection.json"
cp "$prereg" "$out/preregistration.json"
cp "$cpl/protocol/preregistration_amendment_r1_runtime_source_path.json" "$out/"
cp "$cpl/protocol/preregistration_amendment_r2_no_point_abstention.json" "$out/"
cp "$cpl/protocol/preregistration_amendment_r3_infrastructure_resume.json" "$out/"
date -Is > "$out/launched_at.txt"

conditions=(baseline correct coordinate raw_rgbd ptv3_zero semantic_zero semantic_shuffle wrong_scene_1 wrong_scene_2 wrong_scene_3)

run_pipeline() {
  local worker="$1" render="$2" condition
  shift 2
  for condition in "$@"; do
    bash "$resume" "$selection" "$out" "$condition" "$worker" "$render" \
      "0-1" "smoke_${condition}" 4
  done
}

# Four cyclic pipelines use GPU4-7 concurrently while limiting every physical
# GPU to one worker and one Habitat renderer.  Baseline/PTv3-zero and
# correct/coordinate stay device-paired for exact and causal checks.
pipeline_labels=(gpu4_baseline_zero gpu5_correct_coordinate gpu6_semantics gpu7_wrong_scenes)
pids=()
run_pipeline 4 5 baseline ptv3_zero >"$out/logs/pipeline_gpu4.log" 2>&1 & pids+=("$!")
run_pipeline 5 6 correct coordinate >"$out/logs/pipeline_gpu5.log" 2>&1 & pids+=("$!")
run_pipeline 6 7 raw_rgbd semantic_zero semantic_shuffle >"$out/logs/pipeline_gpu6.log" 2>&1 & pids+=("$!")
run_pipeline 7 4 wrong_scene_1 wrong_scene_2 wrong_scene_3 >"$out/logs/pipeline_gpu7.log" 2>&1 & pids+=("$!")
printf '%s\n' "${pids[@]}" > "$out/job_pids.txt"

failed=0
printf 'pipeline\tpid\texit_code\n' > "$out/job_exit_status.tsv"
for index in "${!pids[@]}"; do
  status=0
  wait "${pids[$index]}" || status=$?
  printf '%s\t%s\t%s\n' "${pipeline_labels[$index]}" "${pids[$index]}" "$status" \
    >> "$out/job_exit_status.tsv"
  [[ "$status" -eq 0 ]] || failed=1
done
test "$failed" -eq 0

python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
for condition in "${conditions[@]}"; do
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
printf 'ObjectNav v187/v189/v191 cpl smoke2: PASS\n'
