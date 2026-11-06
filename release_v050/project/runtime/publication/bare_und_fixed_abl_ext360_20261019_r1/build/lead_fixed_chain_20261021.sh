#!/usr/bin/env bash
# Lead orchestration v2 (2026-10-21): replaces lead_fixed_chain_20261020.sh, which waited 17 h for GPU5 free >= 36 GB while another
# user held ~61 GB.  Remaining read-outs: ws1 ws2 ws3 (tag r2), raw (r1, frozen v1), every (v1_2_r1).  nshards adapts to GPU5 free
# memory: n = min(8, (free - 1500) // 4200), launched when n >= 3 (the pipeline's own start check is 4200 MiB x n).  Sharding only
# splits episodes across processes.  A start-check block moves to the next tag; any other failure stops.
set -u
PUB=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication
F=$PUB/bare_und_fixed_abl_ext360_20261019_r1; E=$PUB/bare_und_route_ext360_every_20261019_r1
R=$PUB/bare_und_ext360_rawframes_20261019_r1
MPY=$PUB/../physbench_envs/envs/physbench-objectnav-mtu3d/bin/python
LOG=$F/build/lead_fixed_chain_20261021.log
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG" >> "$F/OPS_LOG_20261019.txt"; }
free5() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 5 | tr -d ' '; }
stage() { python3 -c "import json,sys;print(json.load(open(sys.argv[1])).get('stage',''))" "$1" 2>/dev/null; }
blocked_by_start() { python3 -c "import json,sys;d=json.load(open(sys.argv[1]));sys.exit(0 if d.get('stage')=='blocked' and 'GPU5 free' in d.get('error','') else 1)" "$1" 2>/dev/null; }

run_arm() {  # run_arm ARM SCRIPT TAGS... -- EXTRA ARGS   (output dir arms/<ARM>_<TAG>)
  local arm=$1 script=$2; shift 2
  local tags=(); while [ "$1" != "--" ]; do tags+=("$1"); shift; done; shift
  for tag in "${tags[@]}"; do
    if [ -e "$F/arms/${arm}_${tag}" ]; then
      if [ "$(stage "$F/arms/${arm}_${tag}/status.json")" = "complete" ]; then say "$arm tag $tag already complete"; return 0; fi
      if blocked_by_start "$F/arms/${arm}_${tag}/status.json"; then continue; fi
      say "STOP: $F/arms/${arm}_${tag} exists with stage '$(stage "$F/arms/${arm}_${tag}/status.json")'"; exit 1
    fi
    local n=0
    while :; do f=$(free5); n=$(( (f - 1500) / 4200 )); [ "$n" -gt 8 ] && n=8; [ "$n" -ge 3 ] && break; sleep 60; done
    say "launch $arm tag $tag ($script, nshards $n, GPU5 free $f MiB)"
    (cd "$F" && "$MPY" -B "$script" --arm "$arm" --nshards "$n" --tag "$tag" "$@" > "$F/build/prod_${arm}_${tag}.log" 2>&1)
    local st="$F/arms/${arm}_${tag}/status.json"
    if [ "$(stage "$st")" = "complete" ]; then say "$arm tag $tag complete"; return 0; fi
    if blocked_by_start "$st"; then say "$arm tag $tag blocked by GPU5 start check; next tag"; sleep 120; continue; fi
    say "STOP: $arm tag $tag ended with stage '$(stage "$st")' (see $st)"; exit 1
  done
  say "STOP: $arm exhausted tags"; exit 1
}

say "lead_fixed_chain_20261021 start (supersedes lead_fixed_chain_20261020.sh, killed while waiting for GPU5 >= 36 GB; ws1 had not launched)"
for arm in ws1 ws2 ws3; do run_arm "$arm" run_abl_pipeline.py r2 r3 r4 --; done
s=$(python3 -c "import json;print(json.load(open('$E/scheduler_status_v1_1.json'))['status'])" 2>/dev/null)
if [ "$s" != "complete" ]; then say "STOP: EVERY v1_1 status '$s'"; exit 1; fi
run_arm raw run_abl_pipeline.py r1 r2 r3 -- --rawframes "$R/frames_r1,$R/frames_every_r1"
run_arm every run_abl_pipeline_v1_2.py v1_2_r1 v1_2_r2 v1_2_r3 -- --every-runs "$E/runs/*_chunk*"
say "lead_fixed_chain_20261021 DONE: all read-outs complete"
