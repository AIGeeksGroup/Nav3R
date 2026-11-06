#!/bin/bash
# usage: run_model.sh nav3r|binary INPUT_PARENT OUT_DIR TAG
# Runs the 6 HM3D scenes, then the 27 external sequences, for one model. INPUT_PARENT holds data/.
set -u
. /mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/trial/table2/full/full_env.sh
M=$1; IN=$2; OUT=$3; TAG=$4
mkdir -p $OUT
if [ "$M" = nav3r ]; then
  # Arguments copied from the natural arm of run_e4_confidence_sensitivity_h100.sh, plus the overlay on PYTHONPATH.
  mkdir -p $OUT/hm3d $OUT/external
  export CUDA_VISIBLE_DEVICES=$GPU NAV3R_E4_CONFIDENCE_INTERVENTION=none NAV3R_E4_CONFIDENCE_CONSTANT=0.5 NAV3R_E4_CONFIDENCE_SHUFFLE_SEED=20260831 PYTHONFAULTHANDLER=1
  nav_hm3d() {
    NAV3R_E4_CONFIDENCE_AUDIT_JSONL=$OUT/hm3d/confidence_audit.jsonl PYTHONPATH="$HC:$HC/stream3r:$HC/mvsplat:$OVERLAY" \
    $PY $HC/nav3r/eval/in_domain.py --data_root $IN/data/processed_hm3d --split test --scene_list_file $E/configs/hm3d_nav3r_v1_test.txt \
      --kf_every 1 --max_views 8 --prior_source mvsplat --mvsplat_ckpt $MVS --mvsplat_encoder_cfg $HC/mvsplat/config/model/encoder/costvolume_re10k.yaml \
      --mvsplat_near 0.5 --mvsplat_far 20.0 --point_outlier_quantile 0.99 --no-mvsplat_adaptive_depth \
      --pose_noise_probability 0.0 --pose_noise_translation_std 0.0 --pose_noise_rotation_deg_std 0.0 \
      --geometry_camera_policy input_both --no_save_artifacts --weights $WEIGHTS --output_dir $OUT/hm3d \
      --in_chans 6 --hint_confidence_mode mask_confidence --local_hint_fusion --local_hint_hidden_dim 64
  }
  nav_ext() {
    cd $IN
    NAV3R_E4_CONFIDENCE_AUDIT_JSONL=$OUT/external/confidence_audit.jsonl PYTHONPATH="$XC:$XC/stream3r:$XC/mvsplat:$OVERLAY" \
    $PY $XC/nav3r/eval/out_of_domain_mv_recon.py --external_manifest $E/configs/nav3r_external_blind_v1.json --datasets 7scenes NRGBD \
      --root_7scenes $IN/data/7scenes --root_nrgbd $IN/data/neural_rgbd --size 518 --revisit 1 --mode causal \
      --prior_source mvsplat --mvsplat_ckpt $MVS --mvsplat_encoder_cfg $XC/mvsplat/config/model/encoder/costvolume_re10k.yaml \
      --mvsplat_near 0.5 --mvsplat_far 20.0 --no-mvsplat_adaptive_depth --point_outlier_quantile 0.99 --geometry_camera_policy input_both \
      --icp_threshold 0.1 --no_save_artifacts --weights $WEIGHTS --output_dir $OUT/external --in_chans 6 \
      --hint_confidence_mode mask_confidence --local_hint_fusion --local_hint_hidden_dim 64
  }
  ledger ${TAG}_nav3r_hm3d nav_hm3d > $OUT/hm3d.log 2>&1
  ledger ${TAG}_nav3r_external nav_ext > $OUT/external.log 2>&1
else
  ledger ${TAG}_binary_hm3d $PY $TT/trial_binary_eval.py --weights $BW --data-root $IN/data/processed_hm3d --scene-list $P/hm3d_nav3r_v1_test.txt \
    --output $OUT/hm3d --gpu $GPU --overlay $OVERLAY > $OUT/hm3d.driver.log 2>&1
  ledger ${TAG}_binary_external $PY $T/trial_binary_external_eval.py --weights $BW --data-parent $IN --output $OUT/external --gpu $GPU --overlay $OVERLAY > $OUT/external.driver.log 2>&1
fi
