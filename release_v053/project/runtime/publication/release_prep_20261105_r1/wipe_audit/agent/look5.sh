#!/bin/bash
H=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju
W=$H/workspace/physbench_nav3r_objectnav_20260814
R=$W/runtime
echo "== W/code top"; ls -la $W/code | head -100 | cut -c28-
echo "== git?"; ls -d $W/code/.git $R/staging/memory_fix_20260921/code/.git 2>/dev/null
echo "== stream3r tree"; find $W/code/stream3r -maxdepth 2 | head -40; du -sh --apparent-size $W/code/stream3r; 
echo "== W/code du"; du -sh --apparent-size $W/code/* 2>/dev/null | sort -h | tail -25
echo "== hf_home"; find $R/physbench_envs/hf_home -maxdepth 4 | head -50; du -sh --apparent-size $R/physbench_envs/hf_home/*/* ; 
echo "== torch_home"; ls -la $R/physbench_envs/torch_home
echo "== downloads / archives / sources"; ls -la $R/physbench_envs/downloads $R/physbench_envs/archives $R/physbench_envs/sources $R/physbench_envs/sources/* | cut -c28- | head -60
echo "== scripts"; cat $R/physbench_envs/build_minkowski_h100.sh; cat $R/physbench_envs/extract_physbench_mtu3d_env.sh; cat $R/physbench_envs/download_physbench_hf_models.py; 
echo "== fastsam"; find $R/fastsam -maxdepth 3 | head; ls $R/staging/memory_fix_20260921/code/third_party/; grep -n "fastsam" -i $R/staging/memory_fix_20260921/code/scripts/mtu3d_objectnav_worker.py | head -20;  grep -rn "fastsam_source\|fastsam-source" $R/staging/memory_fix_20260921/code/scripts/run_mtu3d_objectnav_ab.py | head
echo "== mvsplat"; find $R/mvsplat -maxdepth 3 | head -20; 
echo "== mtu3d"; find $R/mtu3d -maxdepth 3 | head -30; du -sh --apparent-size $R/mtu3d/*/*
echo "== zplusm"; find $R/zplusm -maxdepth 3 -type f -printf '%s %p\n' | head; 
echo "== ptv3 sonata"; ls -la $R/ptv3/checkpoints $R/ptv3/sonata | cut -c28- | head -30;  ls -d $R/ptv3/sonata/.git 2>/dev/null
echo "== public_models"; find $R/public_models -maxdepth 4 | head -30; du -sh --apparent-size $R/public_models/*/* 2>/dev/null | head
echo "== models results"; ls -la $R/models $R/results | head
