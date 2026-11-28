#!/usr/bin/env bash
set -euo pipefail

scope="${1:?usage: run_e4_confidence_sensitivity_h100.sh smoke|formal}"
[[ "$scope" == smoke || "$scope" == formal ]]

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
runtime="$root/runtime"
bundle="$runtime/publication/icra2027_v011_new_experiments_20260831"
staging="$runtime/staging/icra_v011_e4_formal_20260831"
external_code="$staging/external_phase3aq"
hm3d_code="$staging/hm3d_phase3am_frozen"
python="$runtime/physbench_envs/envs/physbench-nav3r-reconstruction/bin/python"
weights="$runtime/zplusm/checkpoints/model.safetensors"
mvsplat_ckpt="$runtime/mvsplat/checkpoints/re10k.ckpt"
external_data="$bundle/remote_assets/e4/data"
hm3d_data="$external_data/processed_hm3d"
formal_external_manifest="$bundle/configs/nav3r_external_blind_v1.json"
smoke_external_manifest="$bundle/configs/e4_smoke_external_manifest.json"
formal_hm3d_scenes="$bundle/configs/hm3d_nav3r_v1_test.txt"
smoke_hm3d_scenes="$bundle/configs/e4_smoke_hm3d_scene.txt"
prereg="$bundle/configs/preregistration_e4_confidence_sensitivity_20260831.json"
analyzer="$bundle/code/analyze_e4_confidence_sensitivity.py"
reference_root="$bundle/results/e4_confidence_archived_natural_references"
environment_freeze="$bundle/remote_assets/e4/physbench-nav3r-reconstruction.freeze.txt"
environment_identity="$bundle/remote_assets/e4/physbench-nav3r-reconstruction.identity.json"
hm3d_transfer_manifest="$bundle/remote_assets/e4/data/processed_hm3d_transfer_manifest.json"
external_inventory="$bundle/remote_assets/e4/external_data_inventory_audit.json"
out="$bundle/results/e4_confidence_${scope}_r1"

external_manifest="$formal_external_manifest"
hm3d_scenes="$formal_hm3d_scenes"
if [[ "$scope" == smoke ]]; then
  external_manifest="$smoke_external_manifest"
  hm3d_scenes="$smoke_hm3d_scenes"
fi

test ! -e "$out"
for required in \
  "$external_code/nav3r/eval/out_of_domain_mv_recon.py" \
  "$external_code/nav3r/eval/common.py" \
  "$external_code/nav3r/eval/confidence_intervention.py" \
  "$external_code/stream3r/models/stream3r.py" \
  "$external_code/mvsplat/config/model/encoder/costvolume_re10k.yaml" \
  "$hm3d_code/nav3r/eval/in_domain.py" \
  "$hm3d_code/nav3r/eval/common.py" \
  "$hm3d_code/nav3r/eval/confidence_intervention.py" \
  "$hm3d_code/stream3r/models/stream3r.py" \
  "$hm3d_code/mvsplat/config/model/encoder/costvolume_re10k.yaml" \
  "$python" "$weights" "$mvsplat_ckpt" "$external_manifest" "$hm3d_scenes" \
  "$prereg" "$analyzer" \
  "$environment_freeze" "$environment_identity" \
  "$hm3d_transfer_manifest" "$external_inventory" \
  "$reference_root/HM3D_metrics.json" \
  "$reference_root/7scenes_metrics.json" \
  "$reference_root/NRGBD_metrics.json"; do
  test -e "$required"
done

test "$(sha256sum "$weights" | awk '{print $1}')" = 68d306536b2652ce9f4a0f70ab59ad8aa221cd989a144147dfe1a33eecfcade1
test "$(sha256sum "$mvsplat_ckpt" | awk '{print $1}')" = 83d0d9eaa753fa4a1f925288dc1f90b8c3297fad0ab0f6ed1f11a1c5946da25a
test "$(sha256sum "$formal_external_manifest" | awk '{print $1}')" = 7dec5cad207be8a42220f461e782b7fae8b5756cad7c4883488b6b12628d3046
test "$(sha256sum "$formal_hm3d_scenes" | awk '{print $1}')" = 2127b38638185a8e77c241490174c60cd0268ef131d22e0dcde8c217d6f3839d
test "$(sha256sum "$smoke_external_manifest" | awk '{print $1}')" = c7d5c06bb2d0f638236ee7b86a13d67c25b137fae60789c87ccd3783c202e30c
test "$(sha256sum "$smoke_hm3d_scenes" | awk '{print $1}')" = ec4b1a7438ee76c493fd716f65864b3dc2211c0bd6a84897e9ffb7319961edcf
test "$(sha256sum "$external_code/nav3r/eval/out_of_domain_mv_recon.py" | awk '{print $1}')" = 159b2350daf20d6377acbaad708b4ea04dc6b74a03fe4d1ed27e80f103acc571
test "$(sha256sum "$external_code/nav3r/eval/common.py" | awk '{print $1}')" = bbc710fef77409c25d11e23efcef6fc5acc19a287b1d94e4358bb26090436937
test "$(sha256sum "$external_code/stream3r/models/stream3r.py" | awk '{print $1}')" = 3a3debe011d7239d8f35a5aded7a3fecbacd327e9f30addb585ceded2d0fe75b
test "$(sha256sum "$external_code/mvsplat/config/model/encoder/costvolume_re10k.yaml" | awk '{print $1}')" = 0d527ab4f77c4c892ceca23341ec6cafebc1b8f51881812104e36a9eaa414f7d
test "$(sha256sum "$hm3d_code/nav3r/eval/in_domain.py" | awk '{print $1}')" = d566d6f4d744d601c97cb42c9b84e366f5bcf6edb129fe34c840b66fe8549a6c
test "$(sha256sum "$hm3d_code/nav3r/eval/common.py" | awk '{print $1}')" = eaf067547bd985c934a018df228e9cdaaa4ac8232639754e59091cad03c6adf1
test "$(sha256sum "$hm3d_code/stream3r/models/stream3r.py" | awk '{print $1}')" = 639dcc4b918ee3adf1f0b133aaca73b1f8a0951caef7128223303cb2be1410b0
test "$(sha256sum "$hm3d_code/mvsplat/config/model/encoder/costvolume_re10k.yaml" | awk '{print $1}')" = 0d527ab4f77c4c892ceca23341ec6cafebc1b8f51881812104e36a9eaa414f7d
test "$(sha256sum "$external_code/nav3r/eval/confidence_intervention.py" | awk '{print $1}')" = b72ba76a2307dcbf0cb2106a95111447f91a55e9d1583e174e81d80f86152615
test "$(sha256sum "$hm3d_code/nav3r/eval/confidence_intervention.py" | awk '{print $1}')" = b72ba76a2307dcbf0cb2106a95111447f91a55e9d1583e174e81d80f86152615
test "$(sha256sum "$reference_root/HM3D_metrics.json" | awk '{print $1}')" = 93dfb2aa7e8144361eb290cff26b8e563af4ee518b39c93b0c630b7f1db8741d
test "$(sha256sum "$reference_root/7scenes_metrics.json" | awk '{print $1}')" = 8a77b0302bf198f6128df5bb307521e70ecf06fa62f64d4eb08b9f87f7fc3cc9
test "$(sha256sum "$reference_root/NRGBD_metrics.json" | awk '{print $1}')" = 3e7acc4b705703e53384bbdc477214eac1dbb27233079db62af57e34402c833e
test "$(sha256sum "$environment_freeze" | awk '{print $1}')" = 92b5261d3074700a3a15f612c446bd0eb4bf657cd3862b00eb329fb8465d08eb
test "$(sha256sum "$environment_identity" | awk '{print $1}')" = ea68ec862cdd5179f106f05251c95091799adc8847791d26398b89be33388039
test "$(sha256sum "$hm3d_transfer_manifest" | awk '{print $1}')" = 8e6f91e0d1d022f67b5960d25619c12625626a6d5dc97bbafcf8994d3a464509
test "$(sha256sum "$external_inventory" | awk '{print $1}')" = 6b2145e5678ac303516949ddc7739f22dc9acb757aeaaba55b78914d36c0597a
test "$(sha256sum "$0" | awk '{print $1}')" = "$(jq -r '.immutable_artifacts.runner_sha256' "$prereg")"
test "$(sha256sum "$analyzer" | awk '{print $1}')" = "$(jq -r '.immutable_artifacts.analyzer_sha256' "$prereg")"
jq -e '.created_before_e4_smoke_outcomes == true and .training_allowed == false and .result_direction_gate == false' "$prereg" >/dev/null
"$python" -m pip check

mkdir -p "$out/logs"
cp "$prereg" "$out/preregistration.json"
cp "$external_manifest" "$out/external_manifest.json"
cp "$hm3d_scenes" "$out/hm3d_scenes.txt"
sha256sum "$prereg" "$external_manifest" "$hm3d_scenes" "$analyzer" "$0" \
  "$weights" "$mvsplat_ckpt" \
  "$environment_freeze" "$environment_identity" \
  "$hm3d_transfer_manifest" "$external_inventory" \
  "$external_code/nav3r/eval/out_of_domain_mv_recon.py" \
  "$external_code/nav3r/eval/common.py" \
  "$external_code/stream3r/models/stream3r.py" \
  "$external_code/mvsplat/config/model/encoder/costvolume_re10k.yaml" \
  "$hm3d_code/nav3r/eval/in_domain.py" \
  "$hm3d_code/nav3r/eval/common.py" \
  "$hm3d_code/stream3r/models/stream3r.py" \
  "$hm3d_code/mvsplat/config/model/encoder/costvolume_re10k.yaml" \
  > "$out/input_sha256s.txt"
date -Is > "$out/launched_at.txt"

run_arm() {
  local arm="$1" gpu="$2" intervention="$3"
  local arm_root="$out/$arm"
  mkdir -p "$arm_root/hm3d" "$arm_root/external"
  local hm3d_audit="$arm_root/hm3d/confidence_audit.jsonl"
  local external_audit="$arm_root/external/confidence_audit.jsonl"
  test ! -e "$hm3d_audit"
  test ! -e "$external_audit"

  CUDA_VISIBLE_DEVICES="$gpu" \
  NAV3R_E4_CONFIDENCE_INTERVENTION="$intervention" \
  NAV3R_E4_CONFIDENCE_CONSTANT=0.5 \
  NAV3R_E4_CONFIDENCE_SHUFFLE_SEED=20260831 \
  NAV3R_E4_CONFIDENCE_AUDIT_JSONL="$hm3d_audit" \
  PYTHONPATH="$hm3d_code:$hm3d_code/stream3r:$hm3d_code/mvsplat" \
    "$python" "$hm3d_code/nav3r/eval/in_domain.py" \
      --data_root "$hm3d_data" \
      --split test \
      --scene_list_file "$hm3d_scenes" \
      --kf_every 1 \
      --max_views 8 \
      --prior_source mvsplat \
      --mvsplat_ckpt "$mvsplat_ckpt" \
      --mvsplat_encoder_cfg "$hm3d_code/mvsplat/config/model/encoder/costvolume_re10k.yaml" \
      --mvsplat_near 0.5 \
      --mvsplat_far 20.0 \
      --point_outlier_quantile 0.99 \
      --no-mvsplat_adaptive_depth \
      --pose_noise_probability 0.0 \
      --pose_noise_translation_std 0.0 \
      --pose_noise_rotation_deg_std 0.0 \
      --geometry_camera_policy input_both \
      --no_save_artifacts \
      --weights "$weights" \
      --output_dir "$arm_root/hm3d" \
      --in_chans 6 \
      --hint_confidence_mode mask_confidence \
      --local_hint_fusion \
      --local_hint_hidden_dim 64 \
      > "$out/logs/${arm}_hm3d_gpu${gpu}.log" 2>&1

  CUDA_VISIBLE_DEVICES="$gpu" \
  NAV3R_E4_CONFIDENCE_INTERVENTION="$intervention" \
  NAV3R_E4_CONFIDENCE_CONSTANT=0.5 \
  NAV3R_E4_CONFIDENCE_SHUFFLE_SEED=20260831 \
  NAV3R_E4_CONFIDENCE_AUDIT_JSONL="$external_audit" \
  PYTHONPATH="$external_code:$external_code/stream3r:$external_code/mvsplat" \
    "$python" "$external_code/nav3r/eval/out_of_domain_mv_recon.py" \
      --external_manifest "$external_manifest" \
      --datasets 7scenes NRGBD \
      --root_7scenes "$external_data/7scenes" \
      --root_nrgbd "$external_data/neural_rgbd" \
      --size 518 \
      --revisit 1 \
      --mode causal \
      --prior_source mvsplat \
      --mvsplat_ckpt "$mvsplat_ckpt" \
      --mvsplat_encoder_cfg "$external_code/mvsplat/config/model/encoder/costvolume_re10k.yaml" \
      --mvsplat_near 0.5 \
      --mvsplat_far 20.0 \
      --no-mvsplat_adaptive_depth \
      --point_outlier_quantile 0.99 \
      --geometry_camera_policy input_both \
      --icp_threshold 0.1 \
      --no_save_artifacts \
      --weights "$weights" \
      --output_dir "$arm_root/external" \
      --in_chans 6 \
      --hint_confidence_mode mask_confidence \
      --local_hint_fusion \
      --local_hint_hidden_dim 64 \
      > "$out/logs/${arm}_external_gpu${gpu}.log" 2>&1
}

run_arm natural 4 none & natural_pid=$!
run_arm valid_one 5 valid_one & one_pid=$!
run_arm global_constant 6 global_constant & constant_pid=$!
run_arm valid_shuffle 7 valid_shuffle & shuffle_pid=$!
failed=0
for pid in "$natural_pid" "$one_pid" "$constant_pid" "$shuffle_pid"; do
  if ! wait "$pid"; then failed=1; fi
done
test "$failed" -eq 0

"$python" "$analyzer" \
  --root "$out" \
  --scope "$scope" \
  --reference-hm3d "$reference_root/HM3D_metrics.json" \
  --reference-7scenes "$reference_root/7scenes_metrics.json" \
  --reference-nrgbd "$reference_root/NRGBD_metrics.json" \
  --expected-weight-sha256 68d306536b2652ce9f4a0f70ab59ad8aa221cd989a144147dfe1a33eecfcade1 \
  --output-json "$out/analysis.json" \
  --output-csv "$out/summary.csv" \
  --output-markdown "$out/REPORT_ZH.md" \
  > "$out/analysis.stdout.json"
jq -e '.status == "passed"' "$out/analysis.json" >/dev/null
date -Is > "$out/completed_at.txt"
printf 'E4 confidence sensitivity %s: COMPLETE\n' "$scope"
