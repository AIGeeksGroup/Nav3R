#!/bin/bash
# host side: copy the small outputs out of the disposable restored tree into the trial folder.
T=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication/release_prep_20261105_r1/trial/und
. $T/scripts/env.sh
REST=$R/restore_test/root/runtime/publication
O=$T/outputs; mkdir -p $O
P=$REST/bare_understanding_actual_clusters_ext360_20261011_r1
F=$REST/bare_und_fixed_abl_ext360_20261019_r1
K=$REST/bare_und_route_ext360_20261011_r1
cp -f $P/trialund_status.json $P/trialund_freeze.json $P/trialund_smoke_validation.json $P/trialund_panel_meta.json $O/
for d in trialund_replay_smoke_r1 trialund_replay2_r1; do
  mkdir -p $O/$d; cp -f $P/$d/merged/deployment.jsonl $P/$d/merged/merge.json $O/$d/
  [ -d $P/$d/scores ] && cp -f $P/$d/scores/state_scores.jsonl $P/$d/scores/summary.json $P/$d/sub_panel.json $O/$d/
done
mkdir -p $O/rescore_full; cp -f $P/trialund_rescore_full_r1/summary.json $P/trialund_rescore_full_r1/state_scores.jsonl $O/rescore_full/
for tag in trialund_cap_i50_g4 trialund_cap_i19_g4; do
  mkdir -p $O/chain_$tag; cp -f $P/trialund_chain_$tag/scores/state_scores.jsonl $P/trialund_chain_$tag/merged/deployment.jsonl $O/chain_$tag/
done
for a in nav3r_repro nogate ptv3z fshuf coord ws1 ws2 ws3 raw every; do
  d=$F/arms/smoke_${a}_trialund; mkdir -p $O/arm_$a
  cp -f $d/status.json $d/validation.json $d/scores/state_scores.jsonl $d/scores/summary.json $d/replay/merged/deployment.jsonl $O/arm_$a/
done
cp -f $F/trialund_analysis_full/analysis.json $O/analysis_full.json; cp -f $F/trialund_analysis_selftest/self_test.json $O/analysis_self_test.json; cp -f $F/build/trialund_cpu_tests.json $O/cpu_tests.json
for tag in trialund_cap_i50_g4 trialund_cap_i19_g4 trialund_cap_i50_nonet_g4; do
  c=$K/smoke_runs/$tag
  if [ -d $c ]; then mkdir -p $O/capture_$tag; cp -f $c/completion.json $c/launch.json $c/navigation.log $O/capture_$tag/ 2>/dev/null; cp -f $c/rollout/records_*.jsonl $O/capture_$tag/ 2>/dev/null; fi
done
rm -f $T/strace_replay.raw $T/strace_capture.raw
du -sh $T; du -sh $O
