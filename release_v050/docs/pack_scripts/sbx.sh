#!/bin/bash
# Run a command with the home directory hidden: only the restored tree, the public/HM3D links, and the trial folder are visible.
# Usage: sbx.sh COMMAND [ARGS...]   Inside: project root at its original path, trial folder at $HOME/trial (writable).
H=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju
W=$H/workspace/physbench_nav3r_objectnav_20260814
R=$W/runtime/publication/release_prep_20261105_r1
REST=$R/restore_test/root
exec bwrap --ro-bind / / --dev-bind /dev /dev --proc /proc --bind /tmp /tmp \
  --tmpfs $H \
  --ro-bind $W $H/_orig \
  --bind $REST $W \
  --bind $R/trial $H/trial \
  --ro-bind $REST/_home/miniconda3 $H/miniconda3 \
  --setenv HOME $H --chdir $W \
  "$@"
