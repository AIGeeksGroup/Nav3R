#!/usr/bin/env bash
set -euo pipefail

ROOT="${NAV3R_ROOT:-/opt/data/gaomingju/Nav3R0805}"
STAGE="${NAV3R_FIS_STAGE:-/tmp/nav3r_fis_sync_20260811_c}"
PYTHON="${CORRECTNAV_HABITAT_ENV:-/home/ubuntu/miniconda3/envs/nav3r-habitat}/bin/python"

install -m 0644 "${STAGE}/training_wrapper.py" "${ROOT}/nav3r_fis/model/training_wrapper.py"
install -m 0644 "${STAGE}/fast_policy.py" "${ROOT}/nav3r_fis/model/fast_policy.py"
install -m 0644 "${STAGE}/multimodal_collator.py" "${ROOT}/nav3r_fis/data/multimodal_collator.py"
install -m 0644 "${STAGE}/depth_features.py" "${ROOT}/nav3r_fis/depth_features.py"
install -m 0644 "${STAGE}/point_validity.py" "${ROOT}/nav3r_fis/point_validity.py"
install -m 0644 "${STAGE}/correctnav_policy.py" "${ROOT}/nav3r/navigation/correctnav_policy.py"
install -m 0644 "${STAGE}/correctnav_fis_policy.py" "${ROOT}/nav3r/navigation/correctnav_fis_policy.py"
install -m 0644 "${STAGE}/r2r_closed_loop.py" "${ROOT}/nav3r/navigation/r2r_closed_loop.py"

script_files=(
  collect_r2r_fis_rgbd_cache.py
  run_correctnav_fis_rgbd_materialization_h800.sh
  launch_correctnav_fis_rgbd_train_shards_h800.sh
  materialize_correctnav_fis_depth_features.py
  run_correctnav_fis_depth_materialization_h800.sh
  materialize_correctnav_fis_point_features.py
  run_correctnav_fis_point_materialization_h800.sh
  validate_correctnav_fis_cache_stage.py
  run_correctnav_fis_cache_pipeline_h800.sh
  build_correctnav_fis_training_samples.py
  train_correctnav_fis_lora.py
  run_correctnav_fis_lora_seed_h800.sh
  eval_correctnav_r2r_single_gpu.py
  correctnav_fis_point_worker.py
  run_correctnav_fis_eval_h800.sh
  run_correctnav_fis_formal_panel_h800.sh
  summarize_correctnav_fis_multiseed.py
  build_correctnav_fis_formal_report.py
  audit_correctnav_fis_completion.py
  summarize_correctnav_fis_eval_group.py
  select_correctnav_fis_val_seen.py
  select_correctnav_fis_gate_val_seen.py
  build_correctnav_fis_val_seen_specs.py
  verify_correctnav_fis_formal_assets.py
  freeze_correctnav_fis_formal_config.py
  collect_correctnav_fis_flywheel.py
  build_correctnav_fis_flywheel_index.py
  run_correctnav_fis_flywheel_h800.sh
  run_correctnav_fis_experiment_pipeline_h800.sh
)
for file in "${script_files[@]}"; do
  install -m 0755 "${STAGE}/${file}" "${ROOT}/scripts/${file}"
done

test_files=(
  test_training_wrapper.py
  test_correctnav_fis.py
  test_correctnav_fis_multiseed.py
  test_correctnav_fis_selection_and_flywheel.py
  test_r2r_fis_cache_index.py
  test_correctnav_fis_ablation.py
  test_correctnav_fis_asset_audit.py
  test_correctnav_fis_formal_report.py
  test_correctnav_fis_depth_materialization.py
  test_correctnav_fis_cache_validation.py
)
for file in "${test_files[@]}"; do
  install -m 0644 "${STAGE}/${file}" "${ROOT}/tests/${file}"
done
install -m 0644 "${STAGE}/test_r2r_closed_loop.py" "${ROOT}/nav3r/tests/test_r2r_closed_loop.py"
install -m 0644 "${STAGE}/correctnav_fis_val_seen_candidates.json" \
  "${ROOT}/configs/correctnav_fis_val_seen_candidates.json"

"${PYTHON}" -m py_compile \
  "${ROOT}/nav3r_fis/model/training_wrapper.py" \
  "${ROOT}/nav3r_fis/model/fast_policy.py" \
  "${ROOT}/nav3r_fis/data/multimodal_collator.py" \
  "${ROOT}/nav3r_fis/depth_features.py" \
  "${ROOT}/nav3r_fis/point_validity.py" \
  "${ROOT}/nav3r/navigation/correctnav_policy.py" \
  "${ROOT}/nav3r/navigation/correctnav_fis_policy.py" \
  "${ROOT}/nav3r/navigation/r2r_closed_loop.py" \
  "${ROOT}/scripts/"*.py

for file in "${script_files[@]}"; do
  if [[ "${file}" == *.sh ]]; then
    bash -n "${ROOT}/scripts/${file}"
  fi
done

cd "${ROOT}"
"${PYTHON}" -m pytest -q \
  tests/test_correctnav_fis_multiseed.py \
  tests/test_correctnav_fis_selection_and_flywheel.py \
  tests/test_correctnav_fis.py \
  tests/test_training_wrapper.py \
  tests/test_r2r_fis_cache_index.py \
  tests/test_correctnav_fis_ablation.py \
  tests/test_correctnav_fis_asset_audit.py \
  tests/test_correctnav_fis_formal_report.py \
  nav3r/tests/test_r2r_closed_loop.py
