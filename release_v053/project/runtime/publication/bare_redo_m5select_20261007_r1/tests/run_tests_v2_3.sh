#!/bin/bash
# build-m5 v2_3 test (D10): mh_eval_v2_3 on the v2_2 test replay + stub stage-C files (code paths only, synthetic labels)
set -uo pipefail
X=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication/bare_redo_m5select_20261007_r1
PYN=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/miniconda3/envs/physbench-objectnav-main/bin/python
cd $X; export PYTHONDONTWRITEBYTECODE=1; T=tests/v2_2; O=tests/v2_3; mkdir -p $O
E="$PYN mh_eval_v2_3.py --components components_OLD_PLACEHOLDER_v2_2.json --allow-code-test-components --labels-stub --ta-rows $T/ta_rows_ta_stub.json"
$E --replay-dir $T/replay_gate_synth --out $X/$O/mh_eval_v2_3_gate_synth_C0.json > $O/mh_eval_v2_3_gate_synth_C0.log 2>&1; echo "C0 exit=$?" >> $O/exits.log
$E --replay-dir $T/replay_gate_synth --test-outcomes $T/stub_bare_outcomes_R2.json --test-confirm-select $T/stub_confirm_select_R2.json --out $X/$O/mh_eval_v2_3_gate_synth_R2.json > $O/mh_eval_v2_3_gate_synth_R2.log 2>&1; echo "R2 exit=$?" >> $O/exits.log
