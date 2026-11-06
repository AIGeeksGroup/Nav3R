#!/bin/bash
# Retest on archive revision 6904cecc. Overlay and test tar from the restored tree only; no fallback to _orig. A failure stops here and is reported.
set -u
. /mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/trial/table2/retest/retest_env.sh
cd $T
echo "== R0 provenance"
for f in $OVERLAY $TAR; do [ -L $f ] && { echo "LINK NOT ALLOWED: $f"; exit 9; }; [ -e $f ] || { echo "MISSING: $f"; exit 9; }; done
echo "overlay links into _orig: $(find $OVERLAY -type l -lname '*_orig*' | wc -l); pyc before: $(find $OVERLAY -name '*.pyc' | wc -l)"
PYTHONPATH=$OVERLAY $PY -c "
import numpy,sys
print('numpy',numpy.__version__,numpy.__file__)
print([l.split()[-1] for l in open('/proc/self/maps') if '_multiarray_umath' in l][:1])"
echo "exit $?"

echo "== R1 tar sha256 and extract"
WANT=48227952da326323e4fa517ff481e68a9de49a9528e64c49b53f6b847ea08bde
GOT=$(sha256sum $TAR | cut -d' ' -f1)
echo "tar sha256 $GOT"
echo "want       $WANT  (in published receipt: $(grep -c $WANT $S/completion_published_verification_20260912.json), in asset_manifest: $(grep -c $WANT $S/completion_r2_20260912/asset_manifest.json))"
[ "$GOT" = "$WANT" ] && echo "SHA_OK" || { echo "SHA_MISMATCH"; exit 3; }
mkdir -p $T/inputs
ledger R1_extract tar --no-same-owner -xzf $TAR -C $T/inputs || exit 4
cat > $T/verify_inputs.py <<'EOF'
import hashlib,json,os,sys
m=json.load(open(sys.argv[1])); root=sys.argv[2]
rows=[f for f in m['files'] if f['archive']=='reconstruction_test_inputs.tar.gz']
bad=[f['path'] for f in rows if not os.path.isfile(os.path.join(root,f['path'])) or hashlib.sha256(open(os.path.join(root,f['path']),'rb').read()).hexdigest()!=f['sha256']]
print('manifest rows',len(rows),'bad',len(bad),bad[:5]); sys.exit(1 if bad else 0)
EOF
ledger R1_verify $PY -I $T/verify_inputs.py $S/completion_r2_20260912/asset_manifest.json $T/inputs || exit 4

echo "== R2 rebuild Binary weights"
ledger R2_rebuild_binary $PY $P/restore_adapter_weight.py \
   --initializer $P/hub_download_verification_r1/initializer/nav3r/model_mvsplat_prior.safetensors \
   --adapter $P/hf_release_payload/binary5_retrained_adapter.safetensors \
   --manifest $P/hf_release_payload/adapter_manifest.json \
   --output $T/binary5_rebuilt.safetensors

echo "== R3 (D1) Nav3R, supplement recipe"
ledger R3_nav3r_r3_recipe $PY $S/run_reconstruction_check.py --code $A --data $DATA --weights $WEIGHTS --mvsplat $MVS \
  --output $T/nav3r_r3_recipe --gpu $GPU --dependency-overlay $OVERLAY
tail -n 2 $T/nav3r_r3_recipe/run.log | cut -c1-200

echo "== R4 (D2) Nav3R, E4 natural arm"
mkdir -p $T/nav3r_e4_natural
run_e4() {
  CUDA_VISIBLE_DEVICES=$GPU NAV3R_E4_CONFIDENCE_INTERVENTION=none NAV3R_E4_CONFIDENCE_CONSTANT=0.5 NAV3R_E4_CONFIDENCE_SHUFFLE_SEED=20260831 \
  NAV3R_E4_CONFIDENCE_AUDIT_JSONL=$T/nav3r_e4_natural/confidence_audit.jsonl PYTHONFAULTHANDLER=1 \
  PYTHONPATH="$HC:$HC/stream3r:$HC/mvsplat:$OVERLAY" $PY $HC/nav3r/eval/in_domain.py \
    --data_root $DATA --split test --scene_list_file $SCENE1 --kf_every 1 --max_views 8 --prior_source mvsplat \
    --mvsplat_ckpt $MVS --mvsplat_encoder_cfg $HC/mvsplat/config/model/encoder/costvolume_re10k.yaml \
    --mvsplat_near 0.5 --mvsplat_far 20.0 --point_outlier_quantile 0.99 --no-mvsplat_adaptive_depth \
    --pose_noise_probability 0.0 --pose_noise_translation_std 0.0 --pose_noise_rotation_deg_std 0.0 \
    --geometry_camera_policy input_both --no_save_artifacts --weights $WEIGHTS --output_dir $T/nav3r_e4_natural/hm3d \
    --in_chans 6 --hint_confidence_mode mask_confidence --local_hint_fusion --local_hint_hidden_dim 64
}
ledger R4_nav3r_e4_natural run_e4 > $T/nav3r_e4_natural/run.log 2>&1
tail -n 2 $T/nav3r_e4_natural/run.log | cut -c1-200

echo "== R5 (D3) Binary, rebuilt weights"
ledger R5_binary_rebuilt $PY $T/../trial_binary_eval.py --weights $T/binary5_rebuilt.safetensors --data-root $DATA --scene-list $SCENE1 --output $T/binary_rebuilt --gpu $GPU --overlay $OVERLAY | grep -E 'argv_length|source_eval|exit_code|elapsed'
tail -n 2 $T/binary_rebuilt/evaluator.log | cut -c1-200

echo "== R6 compare"
ledger R6_compare $PY -I $T/retest_compare.py nav3r_r3_recipe=nav3r_r3_recipe/evaluation/HM3D/metrics.json nav3r_e4_natural=nav3r_e4_natural/hm3d/HM3D/metrics.json binary_rebuilt=binary_rebuilt/HM3D/metrics.json

echo "== R7 post checks"
echo "pyc in overlay after runs: $(find $OVERLAY -name '*.pyc' | wc -l)"
echo "_orig mentions in run logs: $(cat $T/nav3r_r3_recipe/run.log $T/nav3r_e4_natural/run.log $T/binary_rebuilt/evaluator.log | grep -c '_orig')"
echo "overlay paths recorded by the runs:"; grep -h -o '"dependency_overlay": "[^"]*"' $T/nav3r_r3_recipe/runtime_environment.json | sed 's#/mnt.*workspace/[^/]*/#$W/#'
grep -h -iE 'skvideo|\.mp4|Traceback' $T/nav3r_r3_recipe/run.log $T/nav3r_e4_natural/run.log $T/binary_rebuilt/evaluator.log | head -5 | cut -c1-200
echo "== done"
