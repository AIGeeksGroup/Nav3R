#!/bin/bash
# Stage C: real inference on hm3d-QHhQZWdMpGJ, the only complete test scene that survives outside data.tar.gz.
set -u
. $HOME/trial/table2/trial_env.sh
cd $T
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader
CODE=$A; [ -f $CODE/nav3r/eval/in_domain.py ] || { echo "reconstruction_frozen_release not restored; using frozen_code"; CODE=$P/frozen_code; }
echo "== C1 Nav3R, supplement recipe (run_reconstruction_check.py unchanged)"
ledger C1_nav3r_r3_recipe $PY $S/run_reconstruction_check.py --code $CODE --data $DATA --weights $WEIGHTS --mvsplat $MVS \
  --output $T/nav3r_r3_recipe --gpu $GPU --dependency-overlay $OVERLAY
tail -n 3 $T/nav3r_r3_recipe/run.log | cut -c1-200

echo "== C2 Nav3R, E4 natural arm (arguments copied from run_e4_confidence_sensitivity_h100.sh)"
mkdir -p $T/nav3r_e4_natural
run_e4() {
  CUDA_VISIBLE_DEVICES=$GPU NAV3R_E4_CONFIDENCE_INTERVENTION=none NAV3R_E4_CONFIDENCE_CONSTANT=0.5 NAV3R_E4_CONFIDENCE_SHUFFLE_SEED=20260831 \
  NAV3R_E4_CONFIDENCE_AUDIT_JSONL=$T/nav3r_e4_natural/confidence_audit.jsonl \
  PYTHONPATH="$1" $PY $HC/nav3r/eval/in_domain.py \
    --data_root $DATA --split test --scene_list_file $SCENE1 --kf_every 1 --max_views 8 --prior_source mvsplat \
    --mvsplat_ckpt $MVS --mvsplat_encoder_cfg $HC/mvsplat/config/model/encoder/costvolume_re10k.yaml \
    --mvsplat_near 0.5 --mvsplat_far 20.0 --point_outlier_quantile 0.99 --no-mvsplat_adaptive_depth \
    --pose_noise_probability 0.0 --pose_noise_translation_std 0.0 --pose_noise_rotation_deg_std 0.0 \
    --geometry_camera_policy input_both --no_save_artifacts --weights $WEIGHTS --output_dir $T/nav3r_e4_natural/hm3d \
    --in_chans 6 --hint_confidence_mode mask_confidence --local_hint_fusion --local_hint_hidden_dim 64
}
ledger C2_nav3r_e4_natural_nooverlay run_e4 "$HC:$HC/stream3r:$HC/mvsplat" > $T/nav3r_e4_natural/run_nooverlay.log 2>&1
tail -n 4 $T/nav3r_e4_natural/run_nooverlay.log | cut -c1-200
if [ ! -f $T/nav3r_e4_natural/hm3d/HM3D/metrics.json ]; then
  echo "E4 recipe failed without overlay; retrying with the dependency overlay added"
  rm -f $T/nav3r_e4_natural/confidence_audit.jsonl
  ledger C2_nav3r_e4_natural_overlay run_e4 "$HC:$HC/stream3r:$HC/mvsplat:$OVERLAY" > $T/nav3r_e4_natural/run_overlay.log 2>&1
  tail -n 4 $T/nav3r_e4_natural/run_overlay.log | cut -c1-200
fi

echo "== C3 Binary, rebuilt weights, historical_eval_config.json"
ledger C3_binary_rebuilt $PY $T/trial_binary_eval.py --weights $T/binary5_rebuilt.safetensors --data-root $DATA --scene-list $SCENE1 --output $T/binary_rebuilt --gpu $GPU
tail -n 3 $T/binary_rebuilt/evaluator.log | cut -c1-200

echo "== compare"
ledger C4_compare $PY -I $T/trial_compare.py nav3r_r3_recipe=nav3r_r3_recipe/evaluation/HM3D/metrics.json nav3r_e4_natural=nav3r_e4_natural/hm3d/HM3D/metrics.json binary_rebuilt=binary_rebuilt/HM3D/metrics.json
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo "== done"
