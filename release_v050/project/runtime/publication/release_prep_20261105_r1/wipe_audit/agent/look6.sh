#!/bin/bash
H=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju
W=$H/workspace/physbench_nav3r_objectnav_20260814
R=$W/runtime
P=$R/publication
A=$P/release_prep_20261105_r1/wipe_audit/agent
cd $P
echo "== interpreters in paper packages (shell+py, excluding runs)"
PK="bare_redo_closedloop_20261007_r1 bare_redo_closedloop_e1p1_20261008_r1 bare_redo_closedloop_c1000_E1_20261011_r1 bare_redo_closedloop_c1000_e1p1_20261011_r1 c1000_build_20261011 paper_tables_20261012 bare_paper_ablations_20261012_r2 paper_abl_build_20261012 paper_ws_bank_build_20261012 bare_und_route_ext360_20261011_r1 bare_understanding_actual_clusters_ext360_20261011_r1 bare_understanding_actual_clusters_20261011_r1 bare_redo_und_route_20261007_r1 bare_redo_und_readout_20261007_r1 und_ext_prereg_20261011 und_ext_report_20261012 bare_active_osg_conf360_20261012_r1 active_redesign_20261012 bare_active_osg_ext360_20261011_r1 bare_active_osg_e1p1_20261011_r1 bare_und_fixed_abl_ext360_20261019_r1 bare_und_route_ext360_every_20261019_r1 bare_und_ext360_rawframes_20261019_r1 bare_active_und_abl_conf360_20261019_r1 und_abl_prereg_20261019 und_abl_build_20261019 bare_redo_train_capture_20261007_r1 bare_redo_train_capture_sup_20261007_r1 bare_redo_gt_train_20261007_r1 bare_redo_p1_20261007_r1 bare_redo_m5select_20261007_r1 bare_redo_confirm_select_20261007_r1 bare_redo_head_20261007_r1 bare_r2_pointwise_semantics_20260920_r1 bare_s1_pointsem_finetune_20260921_r1 bare_memhorizon_20261001_r1"
for p in $PK; do
  [ -d $p ] || { echo MISSING $p; continue; }
  grep -rIhoE '(/[A-Za-z0-9_./-]*|\$[A-Za-z_]+[A-Za-z0-9_/.-]*)/(envs/[A-Za-z0-9_.-]+|bin)/python[0-9.]*' --include='*.py' --include='*.sh' --include='*.json' --include='*.txt' --exclude-dir=runs --exclude-dir=smoke_runs --exclude-dir=gt_clouds --exclude-dir=gt_clouds_v2_1 $p 2>/dev/null | sed "s#$H#~#" | sort | uniq -c | sort -rn | head -6 | sed "s#^#$p  #"
done
grep -rIlE 'miniconda3/envs/physbench-objectnav-(main|ptv3)' --include='*.py' --include='*.sh' --include='*.json' --include='*.txt' --exclude-dir=runs --exclude-dir=smoke_runs $PK 2>/dev/null | head -40
echo "== fastsam imports"
cd $R/staging/memory_fix_20260921/code
sed -n 2750,2790p scripts/mtu3d_objectnav_worker.py
grep -n 'sys.path' scripts/mtu3d_objectnav_worker.py | head -20
grep -rn "fastsam\|FastSAM" -il third_party/MTU3D nav3r scripts/*.py | head
sed -n 450,470p scripts/run_mtu3d_objectnav_ab.py
sed -n 2868,2885p scripts/run_mtu3d_objectnav_ab.py
ls -la $W/code/third_party | cut -c28-
