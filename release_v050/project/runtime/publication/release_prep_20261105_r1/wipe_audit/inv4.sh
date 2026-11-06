#!/bin/bash
H=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju
R=$H/workspace/physbench_nav3r_objectnav_20260814/runtime
W=$R/publication/release_prep_20261105_r1/wipe_audit
g() { du -xk --max-depth=$1 "$2" 2>/dev/null | sort -nr | head -$3 | awk -v H="$H/" '{a=$1/1048576; $1=""; s=$0; sub(H,"~/",s); sub("workspace/physbench_nav3r_objectnav_20260814/runtime/","R/",s); printf "%8.2f %s\n",a,s}'; }
echo "## objectnav_hm3d_v2"; g 2 $R/objectnav_hm3d_v2 22
echo "## habitat"; g 3 $R/habitat 10
echo "## ptv3"; g 1 $R/ptv3 12
echo "## vlnce"; g 1 $R/physbench_vlnce 6
echo "## datasets"; g 2 $R/datasets 6
echo "## zplusm"; g 2 $R/zplusm 8
echo "## public_models"; g 2 $R/public_models 8
echo "## envs"; g 1 $R/physbench_envs 12; g 1 $R/physbench_envs/envs 6
echo "## ~/runtime"; g 2 $H/runtime 14
echo "## hf cache names"; ls $H/.cache/huggingface/hub 2>/dev/null | head -40; ls $R/physbench_envs/hf_home/hub 2>/dev/null | head -20; ls $R/physbench_envs/torch_home/hub/checkpoints 2>/dev/null | head
echo "## nav3r elsewhere"; ls -d $H/xz/*nav3r* $H/*nav3r* $H/*Nav3R* $H/workspace/*nav3r* $H/workspace/*Nav3R* 2>/dev/null
echo "## trace"; tail -2 $W/trace_nav_r1/navigation.log | cut -c1-180; ls -la $W/trace_nav_r1/strace.log | cut -c25-; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | sed -n 5p
