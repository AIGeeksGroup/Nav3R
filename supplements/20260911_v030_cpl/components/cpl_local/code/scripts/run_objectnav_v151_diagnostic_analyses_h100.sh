#!/usr/bin/env bash
# Post-run diagnostics only.  This script never changes a model, threshold,
# rollout record, selection or gate; it materializes analyses even when a
# preceding evidence-chain audit has correctly failed.
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
dev="$runtime/objectnav_hm3d_v2/v144_seed777_two_scene_pilot_20260818"
selection="$runtime/objectnav_hm3d_v2/v56_dev12_scene_disjoint_20260817/selection.json"
partition="$runtime/objectnav_hm3d_v2/v56_dev12_scene_disjoint_20260817/partition_audit.json"
export PYTHONPATH="$code"

causal_args=(--correct "777=$dev/correct_seed777")
point_args=(--correct "777=$dev/correct_seed777")
controls=(
  zero_point_evidence candidate_binding_shuffle ptv3_backbone_zero
  semantic_zero coordinate_shuffle semantic_shuffle raw_rgbd_ptv3
  wrong_scene_1 wrong_scene_2 wrong_scene_3
)
for control in "${controls[@]}"; do
  directory="$dev/controls/${control}_seed777"
  causal_args+=(--control "$control:777=$directory")
  point_args+=(--control "$control:777=$directory")
done

control_csv="zero_point_evidence,candidate_binding_shuffle,ptv3_backbone_zero,semantic_zero,coordinate_shuffle,semantic_shuffle,raw_rgbd_ptv3,wrong_scene_1,wrong_scene_2,wrong_scene_3"
set +e
"$python" "$code/scripts/audit_objectnav_v44_pilot_causality.py" \
  --selection "$selection" --baseline "$dev/baseline" \
  "${causal_args[@]}" --indices 0-11 --expected-episode-count 12 \
  --expected-seed-count 1 --expected-adapter-kind candidate_local_v108 \
  --required-control-modes "$control_csv" --minimum-changed-pair-rate 0.80 \
  --output "$dev/v151_dev12_online_causality_audit.json" >/dev/null
causality_status=$?
set -e
"$python" "$code/scripts/analyze_objectnav_v15_multiseed.py" \
  --selection "$selection" --baseline "$dev/baseline" \
  --seed "777=$dev/correct_seed777" --expected-seed-count 1 \
  --indices 0-11 --bootstrap-samples 100000 \
  --output "$dev/v151_dev12_navigation_analysis.json" >/dev/null
"$python" "$code/scripts/analyze_online_point_controls_v30.py" \
  --task objectnav --selection "$selection" --baseline "$dev/baseline" \
  "${point_args[@]}" --expected-seed-count 1 --indices 0-11 \
  --bootstrap-samples 100000 \
  --output "$dev/v151_dev12_control_analysis.json" >/dev/null

gate_status=not_run
if [[ "$causality_status" -eq 0 ]]; then
  set +e
  "$python" "$code/scripts/gate_objectnav_v147_seed777_dev12.py" \
    --navigation-analysis "$dev/v151_dev12_navigation_analysis.json" \
    --control-analysis "$dev/v151_dev12_control_analysis.json" \
    --causality-audit "$dev/v151_dev12_online_causality_audit.json" \
    --partition-audit "$partition" \
    --output "$dev/v151_dev12_efficacy_gate.json" >/dev/null
  gate_status=$?
  set -e
fi
printf 'v151 diagnostic analyses completed; causality exit=%s gate=%s\n' \
  "$causality_status" "$gate_status"
