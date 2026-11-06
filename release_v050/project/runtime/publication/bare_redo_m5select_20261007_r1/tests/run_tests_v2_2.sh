#!/bin/bash
# build-m5 v2_2 tests (RISK-4 outcome source).  OLD placeholder components + STUB stage-C files + synthetic labels = code
# paths only.  GPU 5 only for the replay (pure PTv3/torch).
set -uo pipefail
R=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime
X=$R/publication/bare_redo_m5select_20261007_r1
PYT=$R/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python
PYN=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/miniconda3/envs/physbench-objectnav-main/bin/python
cd $X; export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8
T=tests/v2_2; CO="--components components_OLD_PLACEHOLDER_v2_2.json --allow-code-test-components"
$PYN tests/make_outcome_stubs_v2_2.py > tests/make_outcome_stubs_v2_2.log 2>&1 || exit 1
CUDA_VISIBLE_DEVICES=5 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PYT m5_replay_v2.py $CO --label-stub --policies M0,M5t09,M4 --episodes 1917a9bff8c2,10e5f8e5a481,0a6ed8aba7b4 --out $X/$T/replay_ta_stub > $T/replay_ta_stub.log 2>&1
CUDA_VISIBLE_DEVICES= $PYT m5_ta_rows_v2.py $CO --episodes 1917a9bff8c2,10e5f8e5a481,0a6ed8aba7b4 --out $X/$T/ta_rows_ta_stub.json > $T/ta_rows_ta_stub.log 2>&1
$PYN tests/t_gate_synth_v1.py $T/replay_ta_stub $T/replay_gate_synth; $PYN tests/t_f1_synth_v1.py $T/replay_ta_stub $T/replay_f1_synth; $PYN tests/t_drop_synth_v1.py $T/replay_ta_stub $T/replay_drop_synth
E="$PYN mh_eval_v2_2.py $CO --labels-stub --ta-rows $T/ta_rows_ta_stub.json"
for t in ta_stub gate_synth f1_synth drop_synth; do $E --replay-dir $T/replay_$t --out $X/$T/mh_eval_v2_2_$t.json > $T/mh_eval_v2_2_$t.log 2>&1; echo "$t exit=$?" >> $T/exits.log; done
# adopted rule radius(2.0) with an earlier successful STOP of 0a6ed8ab (test override of the stage-C files)
$E --replay-dir $T/replay_gate_synth --test-outcomes $T/stub_bare_outcomes_R2.json --test-confirm-select $T/stub_confirm_select_R2.json --out $X/$T/mh_eval_v2_2_gate_synth_R2.json > $T/mh_eval_v2_2_gate_synth_R2.log 2>&1; echo "gate_synth_R2 exit=$?" >> $T/exits.log
# must be refused: rule mismatch, missing identity, C0 outcome != record
$E --replay-dir $T/replay_ta_stub --test-outcomes $T/stub_bare_outcomes_R2.json --out $X/$T/no1.json > $T/refuse_rule_mismatch.log 2>&1; echo "refuse_rule_mismatch exit=$?" >> $T/exits.log
$E --replay-dir $T/replay_ta_stub --test-outcomes $T/stub_bare_outcomes_C0_missing1.json --out $X/$T/no2.json > $T/refuse_missing_identity.log 2>&1; echo "refuse_missing_identity exit=$?" >> $T/exits.log
$E --replay-dir $T/replay_ta_stub --test-outcomes $T/stub_bare_outcomes_C0_inconsistent.json --out $X/$T/no3.json > $T/refuse_c0_inconsistent.log 2>&1; echo "refuse_c0_inconsistent exit=$?" >> $T/exits.log
# must be refused: components without the v2_2 sections (v2 OLD placeholder)
$PYN mh_eval_v2_2.py --components components_OLD_PLACEHOLDER.json --allow-code-test-components --labels-stub --ta-rows tests/ta_rows_ta_stub.json --replay-dir tests/replay_ta_stub --out $X/$T/no4.json > $T/refuse_v2_components.log 2>&1; echo "refuse_v2_components exit=$?" >> $T/exits.log
echo ALLDONE >> $T/exits.log
