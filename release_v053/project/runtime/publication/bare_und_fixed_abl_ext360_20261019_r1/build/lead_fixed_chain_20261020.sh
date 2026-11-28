#!/usr/bin/env bash
# Lead orchestration (2026-10-20): re-run the EXT360 read-out arms that were blocked by the GPU5 start check (tag r2), then,
# after the EVERY v1_1 capture completes, restore the active caps and run the RAW (frozen v1) and EVERY (v1_2) read-outs.
# Each arm waits for GPU5 free >= NEED MiB before launching; a start-check block moves to the next tag; any other failure stops.
set -u
PUB=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication
F=$PUB/bare_und_fixed_abl_ext360_20261019_r1; E=$PUB/bare_und_route_ext360_every_20261019_r1
R=$PUB/bare_und_ext360_rawframes_20261019_r1; A=$PUB/bare_active_und_abl_conf360_20261019_r1
MPY=$PUB/../physbench_envs/envs/physbench-objectnav-mtu3d/bin/python
NEED=36000
LOG=$F/build/lead_fixed_chain_20261020.log
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG" >> "$F/OPS_LOG_20261019.txt"; }
free5() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 5 | tr -d ' '; }
stage() { python3 -c "import json,sys;print(json.load(open(sys.argv[1])).get('stage',''))" "$1" 2>/dev/null; }
blocked_by_start() { python3 -c "import json,sys;d=json.load(open(sys.argv[1]));sys.exit(0 if d.get('stage')=='blocked' and 'GPU5 free' in d.get('error','') else 1)" "$1" 2>/dev/null; }

run_arm() {  # run_arm ARM SCRIPT OUTPREFIX TAGS... -- EXTRA ARGS
  local arm=$1 script=$2 prefix=$3; shift 3
  local tags=(); while [ "$1" != "--" ]; do tags+=("$1"); shift; done; shift
  for tag in "${tags[@]}"; do
    while [ "$(free5)" -lt "$NEED" ]; do sleep 60; done
    say "launch $arm tag $tag ($script, GPU5 free $(free5) MiB)"
    (cd "$F" && "$MPY" -B "$script" --arm "$arm" --nshards 8 --tag "$tag" "$@" > "$F/build/prod_${arm}_${tag}.log" 2>&1)
    local st="$F/arms/${prefix}_${tag}/status.json"
    if [ "$(stage "$st")" = "complete" ]; then say "$arm tag $tag complete"; return 0; fi
    if blocked_by_start "$st"; then say "$arm tag $tag blocked by GPU5 start check; next tag"; sleep 300; continue; fi
    say "STOP: $arm tag $tag ended with stage '$(stage "$st")' (see $st)"; exit 1
  done
  say "STOP: $arm exhausted tags"; exit 1
}

say "lead_fixed_chain start (blocked r1 arms: fshuf coord ws1 ws2 ws3 had only a start-check status; never ran)"
for arm in fshuf coord ws1 ws2 ws3; do run_arm "$arm" run_abl_pipeline.py "$arm" r2 r3 r4 --; done
while :; do
  s=$(python3 -c "import json;print(json.load(open('$E/scheduler_status_v1_1.json'))['status'])" 2>/dev/null)
  [ "$s" = "running" ] || [ -z "$s" ] || break; sleep 180
done
printf '%s\n' '{"4": 6, "6": 6, "7": 6}' > "$A/controller_caps.json"
echo "$(date -u +%FT%TZ) lead: EVERY v1_1 ended ($s); caps restored 6/6/6 (lead_fixed_chain_20261020.sh)." >> "$A/OPS_LOG_20261019.txt"
say "EVERY v1_1 status: $s; active caps restored 6/6/6"
if [ "$s" != "complete" ]; then say "STOP: EVERY v1_1 not complete"; exit 1; fi
run_arm raw run_abl_pipeline.py raw r1 r2 r3 -- --rawframes "$R/frames_r1,$R/frames_every_r1"
run_arm every run_abl_pipeline_v1_2.py every v1_2_r1 v1_2_r2 v1_2_r3 -- --every-runs "$E/runs/*_chunk*"
say "lead_fixed_chain DONE: all read-outs complete"
