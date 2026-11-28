#!/bin/bash
# Stage B: workaround inputs in the trial folder only. No change to the restored tree.
#  - reconstruction_test_inputs.tar.gz is not in the archive; the copy in _orig is used, after checking its sha256 against the published HF LFS sha.
#  - the Binary full weights are rebuilt from the public initializer and the adapter, as a third party would.
set -u
. $HOME/trial/table2/trial_env.sh
cd $T
TAR=$O/runtime/publication/nav3r_v030_supplement_20260911/completion_r2_20260912/reconstruction_test_inputs.tar.gz
WANT=48227952da326323e4fa517ff481e68a9de49a9528e64c49b53f6b847ea08bde
GOT=$(sha256sum $TAR | cut -d' ' -f1)
echo "tar sha256 $GOT (want $WANT, source: published receipt in restored tree)"
grep -c $WANT $S/completion_published_verification_20260912.json
[ "$GOT" = "$WANT" ] || { echo SHA_MISMATCH; exit 3; }
mkdir -p $T/inputs
ledger B_extract_inputs tar --no-same-owner -xzf $TAR -C $T/inputs
cat > $T/verify_inputs.py <<'EOF'
import hashlib,json,os,sys
m=json.load(open(sys.argv[1])); root=sys.argv[2]
rows=[f for f in m['files'] if f['archive']=='reconstruction_test_inputs.tar.gz']
bad=[]
for f in rows:
    p=os.path.join(root,f['path'])
    if not os.path.isfile(p) or hashlib.sha256(open(p,'rb').read()).hexdigest()!=f['sha256']: bad.append(f['path'])
print('manifest rows',len(rows),'bad',len(bad),bad[:5])
sys.exit(1 if bad else 0)
EOF
ledger B_verify_inputs $PY -I $T/verify_inputs.py $S/completion_r2_20260912/asset_manifest.json $T/inputs
find $T/inputs -maxdepth 4 | head -20
du -sh $T/inputs

echo "== rebuild Binary full weights from initializer + adapter"
ls -la $P/hub_download_verification_r1/initializer/nav3r/ $P/hf_release_payload/
(cd $T && ledger B_rebuild_binary $PY $P/restore_adapter_weight.py \
   --initializer $P/hub_download_verification_r1/initializer/nav3r/model_mvsplat_prior.safetensors \
   --adapter $P/hf_release_payload/binary5_retrained_adapter.safetensors \
   --manifest $P/hf_release_payload/adapter_manifest.json \
   --output $T/binary5_rebuilt.safetensors)
ls -la $T/binary5_rebuilt.safetensors
echo "== done"
