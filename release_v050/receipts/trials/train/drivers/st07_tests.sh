source $HOME/trial/train/drivers/common.sh
cd $S || exit 9
export CUDA_VISIBLE_DEVICES=5
# tests/ writes into its own package dir: give it a writable copy so the shared restored tree stays untouched (nested bwrap over the sandbox).
OV=$T/overlay/tests; rm -rf $OV; mkdir -p $T/overlay; cp -a $S/tests $OV; rm -rf $OV/crash_resume $OV/chain_v2_1
IDS=$($PY -c "
import json
ids=[json.loads(l)['identity'] for l in open('$S/prepared_train_v2_ident_index/index_p1v2.jsonl')]
print(','.join(next(i for i in ids if i.startswith(p)) for p in ('93cc07068f92','c3a604cdd7fd')))")
echo "episodes $IDS"
run test_crash_resume bwrap --bind / / --dev-bind /dev /dev --proc /proc --bind $OV $S/tests --chdir $S --setenv PYTHONDONTWRITEBYTECODE 1 \
    $PY tests/t_crash_resume_v2_1.py --episodes $IDS --backbone $FS1/best_backbone.pt --pointsem $FS1/best_pointsem.pt --out-json $S/tests/t_crash_resume_v2_1.json
run test_chain bwrap --bind / / --dev-bind /dev /dev --proc /proc --bind $OV $S/tests --chdir $S --setenv PYTHONDONTWRITEBYTECODE 1 \
    $PY tests/t_chain_v2_1.py --rows tests/stream_v2_1 --out-json $S/tests/t_chain_v2_1.json
