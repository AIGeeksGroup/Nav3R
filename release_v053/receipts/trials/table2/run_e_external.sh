#!/bin/bash
# Stage E: real external entry with the formal 27-sequence manifest, to reach the data check; then recompute Table II from records.
set -u
. $HOME/trial/table2/trial_env.sh
OV=$O/runtime/publication/nav3r_v030_supplement_20260911/reconstruction_dependency_overlay_r2_20260912
mkdir -p $T/external_attempt_formal
cd $T/external_attempt_formal
echo "== E1 external, formal manifest, Nav3R, E4 data roots"
PYTHONPATH="$XC:$XC/stream3r:$XC/mvsplat:$OV" CUDA_VISIBLE_DEVICES=$GPU ledger E1_external_formal $PY $XC/nav3r/eval/out_of_domain_mv_recon.py \
  --external_manifest $E/configs/nav3r_external_blind_v1.json --datasets 7scenes NRGBD \
  --root_7scenes $E/remote_assets/e4/data/7scenes --root_nrgbd $E/remote_assets/e4/data/neural_rgbd --size 518 --revisit 1 --mode causal \
  --prior_source mvsplat --mvsplat_ckpt $MVS --mvsplat_encoder_cfg $XC/mvsplat/config/model/encoder/costvolume_re10k.yaml \
  --mvsplat_near 0.5 --mvsplat_far 20.0 --no-mvsplat_adaptive_depth --point_outlier_quantile 0.99 --geometry_camera_policy input_both \
  --icp_threshold 0.1 --no_save_artifacts --weights $WEIGHTS --output_dir $T/external_attempt_formal/out --in_chans 6 \
  --hint_confidence_mode mask_confidence --local_hint_fusion --local_hint_hidden_dim 64 > run.log 2>&1
tail -n 4 run.log | cut -c1-240
cd $T
echo "== E2 binary external runner"
(cd $P && ledger E2_binary_external $PY run_historical_external_eval.py --weights $T/binary5_rebuilt.safetensors --output-name trial_table2_external_probe --gpu $GPU) 2>&1 | tail -n 3 | cut -c1-240
ls -d $P/trial_table2_external_probe 2>/dev/null && { cat $P/trial_table2_external_probe/evaluation_preregistration.json | head -c 300; echo; rm -rf $P/trial_table2_external_probe; echo "removed probe output from disposable restored tree"; }
echo "== E3 recompute Table II from records"
ledger E3_recompute $PY -I $T/trial_recompute.py
echo "== done"
