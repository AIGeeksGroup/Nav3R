#!/bin/bash
# read-only: symlink scan; output only under AGENT dir
H=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju
W=$H/workspace/physbench_nav3r_objectnav_20260814
R=$W/runtime
A=$R/publication/release_prep_20261105_r1/wipe_audit/agent
# all symlinks in project (excluding env site-packages noise is kept separate)
find $W -type l -not -path '*/physbench_envs/*' -printf '%p\t%l\n' 2>/dev/null > $A/symlinks_project.tsv
find $R/physbench_envs -type l -printf '%p\t%l\n' 2>/dev/null > $A/symlinks_envs.tsv
wc -l $A/symlinks_project.tsv $A/symlinks_envs.tsv > $A/inv2.done
