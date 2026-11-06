#!/bin/bash
# Stage D: same three evaluations as stage C, but the dependency overlay is read from _orig because the restored copy lost its compiled files.
# This is a workaround, reported in RESULT.md. The restored tree is not changed.
set -u
. $HOME/trial/table2/trial_env.sh
cd $T
OV=$O/runtime/publication/nav3r_v030_supplement_20260911/reconstruction_dependency_overlay_r2_20260912
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader | sed -n 5,6p
CODE=$A
echo "== D1 Nav3R, supplement recipe, code = restored reconstruction_frozen_release"
ledger D1_nav3r_r3_recipe $PY $S/run_reconstruction_check.py --code $CODE --data $DATA --weights $WEIGHTS --mvsplat $MVS \
  --output $T/nav3r_r3_recipe_fullov --gpu $GPU --dependency-overlay $OV
tail -n 2 $T/nav3r_r3_recipe_fullov/run.log | cut -c1-220

echo "== D2 Nav3R, E4 natural arm, overlay added"
mkdir -p $T/nav3r_e4_natural_fullov
run_e4() {
  CUDA_VISIBLE_DEVICES=$GPU NAV3R_E4_CONFIDENCE_INTERVENTION=none NAV3R_E4_CONFIDENCE_CONSTANT=0.5 NAV3R_E4_CONFIDENCE_SHUFFLE_SEED=20260831 \
  NAV3R_E4_CONFIDENCE_AUDIT_JSONL=$2/confidence_audit.jsonl PYTHONFAULTHANDLER=1 \
  PYTHONPATH="$1" $PY $HC/nav3r/eval/in_domain.py \
    --data_root $DATA --split test --scene_list_file $SCENE1 --kf_every 1 --max_views 8 --prior_source mvsplat \
    --mvsplat_ckpt $MVS --mvsplat_encoder_cfg $HC/mvsplat/config/model/encoder/costvolume_re10k.yaml \
    --mvsplat_near 0.5 --mvsplat_far 20.0 --point_outlier_quantile 0.99 --no-mvsplat_adaptive_depth \
    --pose_noise_probability 0.0 --pose_noise_translation_std 0.0 --pose_noise_rotation_deg_std 0.0 \
    --geometry_camera_policy input_both --no_save_artifacts --weights $WEIGHTS --output_dir $2/hm3d \
    --in_chans 6 --hint_confidence_mode mask_confidence --local_hint_fusion --local_hint_hidden_dim 64
}
ledger D2_nav3r_e4_natural run_e4 "$HC:$HC/stream3r:$HC/mvsplat:$OV" $T/nav3r_e4_natural_fullov > $T/nav3r_e4_natural_fullov/run.log 2>&1
tail -n 2 $T/nav3r_e4_natural_fullov/run.log | cut -c1-220

echo "== D3 Binary, rebuilt weights, historical_eval_config.json"
ledger D3_binary_rebuilt $PY $T/trial_binary_eval.py --weights $T/binary5_rebuilt.safetensors --data-root $DATA --scene-list $SCENE1 --output $T/binary_rebuilt_fullov --gpu $GPU --overlay $OV | grep -v -E '^\s+"/mnt|^\s+\[|^\s+\],?$'
tail -n 2 $T/binary_rebuilt_fullov/evaluator.log | cut -c1-220

echo "== D4 compare"
ledger D4_compare $PY -I $T/trial_compare.py nav3r_r3_recipe=nav3r_r3_recipe_fullov/evaluation/HM3D/metrics.json nav3r_e4_natural=nav3r_e4_natural_fullov/hm3d/HM3D/metrics.json binary_rebuilt=binary_rebuilt_fullov/HM3D/metrics.json

echo "== D5 no-overlay E4 again with a fault handler, to see where it crashes"
mkdir -p $T/nav3r_e4_nooverlay_fault
ledger D5_e4_nooverlay_fault run_e4 "$HC:$HC/stream3r:$HC/mvsplat" $T/nav3r_e4_nooverlay_fault > $T/nav3r_e4_nooverlay_fault/run.log 2>&1
grep -n -A14 -E 'Fatal Python error|Current thread' $T/nav3r_e4_nooverlay_fault/run.log | head -30 | cut -c1-200

echo "== D6 Qpor2mEya8F, Nav3R: the second available scene, expected to stop at a missing depth file"
echo hm3d-Qpor2mEya8F > $T/scene_Qpor.txt
mkdir -p $T/nav3r_qpor
CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH="$A:$A/stream3r:$A/mvsplat:$OV" ledger D6_nav3r_qpor $PY $A/nav3r/eval/in_domain.py \
  --data_root $DATA --split test --scene_list_file $T/scene_Qpor.txt --kf_every 1 --max_views 8 --prior_source mvsplat \
  --mvsplat_ckpt $MVS --mvsplat_encoder_cfg $A/mvsplat/config/model/encoder/costvolume_re10k.yaml \
  --mvsplat_near 0.5 --mvsplat_far 20.0 --point_outlier_quantile 0.99 --no-mvsplat_adaptive_depth \
  --geometry_camera_policy input_both --no_save_artifacts --weights $WEIGHTS --output_dir $T/nav3r_qpor/evaluation \
  --in_chans 6 --hint_confidence_mode mask_confidence --local_hint_fusion --local_hint_hidden_dim 64 > $T/nav3r_qpor/run.log 2>&1
tail -n 3 $T/nav3r_qpor/run.log | cut -c1-220

echo "== D7 external smoke (Nav3R, E4 smoke manifest): no external data exists"
mkdir -p $T/external_attempt
PYTHONPATH="$XC:$XC/stream3r:$XC/mvsplat:$OV" CUDA_VISIBLE_DEVICES=$GPU ledger D7_external_smoke $PY $XC/nav3r/eval/out_of_domain_mv_recon.py \
  --external_manifest $E/configs/e4_smoke_external_manifest.json --datasets 7scenes NRGBD \
  --root_7scenes $E/remote_assets/e4/data/7scenes --root_nrgbd $E/remote_assets/e4/data/neural_rgbd --size 518 --revisit 1 --mode causal \
  --prior_source mvsplat --mvsplat_ckpt $MVS --mvsplat_encoder_cfg $XC/mvsplat/config/model/encoder/costvolume_re10k.yaml \
  --mvsplat_near 0.5 --mvsplat_far 20.0 --no-mvsplat_adaptive_depth --point_outlier_quantile 0.99 --geometry_camera_policy input_both \
  --icp_threshold 0.1 --no_save_artifacts --weights $WEIGHTS --output_dir $T/external_attempt/out --in_chans 6 \
  --hint_confidence_mode mask_confidence --local_hint_fusion --local_hint_hidden_dim 64 > $T/external_attempt/run.log 2>&1
tail -n 3 $T/external_attempt/run.log | cut -c1-260
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | sed -n 5,6p
echo "== done"
