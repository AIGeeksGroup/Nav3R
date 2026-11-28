#!/bin/bash
# build-m5 v2_1 eval tests (CPU; OLD placeholder components + synthetic labels = code-path tests only)
set -uo pipefail
R=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime
X=$R/publication/bare_redo_m5select_20261007_r1
PYN=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/miniconda3/envs/physbench-objectnav-main/bin/python
cd $X; export PYTHONDONTWRITEBYTECODE=1
C="--components components_OLD_PLACEHOLDER.json --allow-code-test-components --labels-stub --ta-rows tests/ta_rows_ta_stub.json"
for t in ta_stub gate_synth drop_synth; do
  $PYN mh_eval_v2_1.py $C --replay-dir tests/replay_$t --out $X/tests/mh_eval_v2_1_$t.json > tests/mh_eval_v2_1_$t.log 2>&1
done
$PYN tests/t_f1_synth_v1.py tests/replay_ta_stub tests/replay_f1_synth
$PYN mh_eval_v2_1.py $C --replay-dir tests/replay_f1_synth --out $X/tests/mh_eval_v2_1_f1_synth.json > tests/mh_eval_v2_1_f1_synth.log 2>&1
# refusal check: --allow-missing-ta with use=selection components (temporary file, deleted right after)
$PYN -c "import json; c=json.load(open('components_OLD_PLACEHOLDER.json')); c['use']='selection'; c['label']='REFUSAL_TEST_ONLY'; json.dump(c, open('tests/components_REFUSAL_TEST_ONLY.json','w'))"
$PYN mh_eval_v2_1.py --components tests/components_REFUSAL_TEST_ONLY.json --allow-missing-ta --replay-dir tests/replay_ta_stub --ta-rows tests/ta_rows_ta_stub.json --out $X/tests/should_not_exist.json > tests/t_refuse_missing_ta_v2_1.log 2>&1; echo "exit=$?" >> tests/t_refuse_missing_ta_v2_1.log
rm -f tests/components_REFUSAL_TEST_ONLY.json
