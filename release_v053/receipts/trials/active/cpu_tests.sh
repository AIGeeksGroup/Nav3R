#!/bin/bash
# Run inside the sandbox.  CPU self-tests of the frozen pipeline, exit code of each printed.
H=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju
W=$H/workspace/physbench_nav3r_objectnav_20260814
PUB=$W/runtime/publication
P=$PUB/bare_active_osg_conf360_20261012_r1
A=$PUB/bare_active_und_abl_conf360_20261019_r1
D=$PUB/active_redesign_20261012
HPY=$W/runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python
WPY=$W/runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=
run() { echo "### $*"; "$@"; echo "### exit $?"; }
echo "habitat39: $($HPY -V 2>&1)  mtu3d: $($WPY -V 2>&1)"
cd $P
run $HPY -B setup_and_run.py selftest
run $WPY -B -c 'import active_capture,json; print(json.dumps(active_capture.tests())); print(json.dumps(active_capture.test_same_input_proposer()))'
cd $A
run $HPY -B setup_and_run_und_abl.py selftest
run $WPY -B -c 'import active_capture_abl as a,json; print(json.dumps(a.tests())); print(json.dumps(a.test_same_input_proposer()))'
run $WPY -B und_abl_smoke_check.py --worker-tests
cd $D
run $HPY -B score_active_ref_v1.py --tests
cd $A
run $HPY -B score_active_ref_v1.py --tests
run $HPY -B und_abl_chunk_pipeline.py --tests
