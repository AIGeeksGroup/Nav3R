#!/bin/bash
H=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju
R=$H/workspace/physbench_nav3r_objectnav_20260814/runtime
W=$R/publication/release_prep_20261105_r1/wipe_audit
C=$H/.cache/huggingface/hub/models--AIGeeksGroup--Nav3R
echo "## cached AIGeeksGroup/Nav3R"; du -shL $C 2>/dev/null; find $C -type l 2>/dev/null | sed "s#$C/##" | head -40; ls $C/refs 2>/dev/null; cat $C/refs/main 2>/dev/null
ls $H/.cache/huggingface/hub | sed -n '41,120p' | grep -i -E 'nav|aigeeks|mtu|sonata|stream|vggt|mvsplat|clip|bert|fastsam' 
echo "## hf_home"; du -xk --max-depth=3 $R/physbench_envs/hf_home 2>/dev/null | sort -nr | head -10 | awk '{printf "%7.2f %s\n",$1/1048576,$2}' | sed "s#$R/##"
echo "## archives"; ls -la $R/physbench_envs/archives | cut -c25- | head
echo "## vlnce data"; ls $R/physbench_vlnce/data | head; 
echo "## onpolicy capture users"; grep -l 'bare_onpolicy_capture_train600_r3' $R/publication/bare_redo_*/package_config.json $R/publication/bare_redo_*/*.py $R/publication/bare_redo_*/*.json 2>/dev/null | sed "s#$R/##" | head -12
echo "## trace"; tail -2 $W/trace_nav_r1/navigation.log | cut -c1-180; ls -la $W/trace_nav_r1/strace.log | cut -c25-; cat $W/trace_nav_r1/completion.json 2>/dev/null; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | sed -n 5p
