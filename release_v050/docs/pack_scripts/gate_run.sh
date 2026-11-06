#!/bin/bash
# Run episode 765 with the home directory hidden: only the restored tree, plus the public and HM3D files named in external_sha256, are visible.
set -u
H=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju
W=$H/workspace/physbench_nav3r_objectnav_20260814
R=$W/runtime/publication/release_prep_20261105_r1
REST=$R/restore_test/root
GPU=${1:-4}
~/.hf-cli/venv/bin/python -I $R/restore_test/gate_prepare.py $REST $R/pack/external_sha256.tsv.gz
OUT=$W/runtime/publication/release_gate_r1
exec bwrap --ro-bind / / --dev-bind /dev /dev --proc /proc --bind /tmp /tmp \
  --tmpfs $H \
  --ro-bind $W $H/_orig \
  --bind $REST $W \
  --ro-bind $R/restore_test/gate_nav_v1.py $H/gate_nav_v1.py \
  --ro-bind $REST/_home/miniconda3 $H/miniconda3 \
  --setenv HOME $H --chdir $W \
  /usr/bin/python3 -I $H/gate_nav_v1.py $OUT 2d0252694290a8a246397633aede0eb13b0b2f0234ec1e5cd9b84a33ced94c63 $GPU
