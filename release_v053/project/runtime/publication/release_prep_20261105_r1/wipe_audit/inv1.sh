#!/bin/bash
H=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju
R=$H/workspace/physbench_nav3r_objectnav_20260814/runtime
P=$R/publication
cd $P
echo "### closed-loop pkg"; ls bare_redo_closedloop_c1000_e1p1_20261011_r1 | head -40
echo "### runs"; ls bare_redo_closedloop_c1000_e1p1_20261011_r1/runs | head -8
echo "### paper ablations"; ls bare_paper_ablations_20261012_r2 | head -40
echo "### symlinks directly under runtime"; find $R -maxdepth 2 -type l -printf '%p -> %l\n' 2>/dev/null | sed "s#$H/##g" | head -30
echo "### habitat data"; ls -la $R/habitat/data 2>/dev/null | cut -c30- | head; ls -la $R/habitat/data/scene_datasets 2>/dev/null | cut -c30- | head; ls $R/habitat/data/scene_datasets/hm3d 2>/dev/null | head
echo "### models"; ls -la $R/models 2>/dev/null | cut -c30- | head -30
echo "### datasets"; ls -la $R/datasets 2>/dev/null | cut -c30- | head -30
echo "### envs"; ls $R/physbench_envs $R/physbench_envs/envs 2>/dev/null | head -30
