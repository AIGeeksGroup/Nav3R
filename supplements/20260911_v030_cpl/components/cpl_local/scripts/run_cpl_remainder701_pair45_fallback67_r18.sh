#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
runtime="$root/runtime"
cpl="$runtime/staging/objectnav_v187_v189_v191_cpl_20260901"
resume="$cpl/scripts/run_cpl_condition_resume.sh"
selection="$cpl/selections/v191_cpl_remainder701.json"
r17_amendment="$cpl/protocol/preregistration_amendment_r17_remainder701_execution.json"
r18_amendment="$cpl/protocol/preregistration_amendment_r18_pair45_fallback67.json"
output="$runtime/objectnav_hm3d_v2/v191_cpl_remainder701_val36_r1_20260905"

# Scheduling-only fallback declared in r17: retain pair45's frozen shards and
# condition order, but use GPU6 for the worker and GPU7 for Habitat rendering.
worker=6
render=7
shards=("0-87" "88-175" "176-263" "264-350" "351-438" "439-526" "527-613" "614-700")
shard_ids=(1 3 5 7)

for path in "$resume" "$selection" "$r17_amendment" "$r18_amendment"; do
  test -s "$path"
done
test -s "$output/pair67_completed_at.txt"

mkdir -p "$output/logs" "$output/resume"
cp "$r18_amendment" "$output/"
status_file="$output/queue_status_r18_pair45_fallback67.tsv"
if [[ ! -s "$status_file" ]]; then
  printf 'timestamp\tqueue\tcondition\tshard\texit_code\tindices\tworker_gpu\trenderer_gpu\n' > "$status_file"
fi
date -Is > "$output/pair45_fallback67_started_at.txt"
sha256sum "$selection" "$r17_amendment" "$r18_amendment" "$resume" \
  "$cpl/scripts/run_cpl_remainder701_pair45_fallback67_r18.sh" \
  > "$output/formal_input_sha256s_r18_pair45_fallback67.txt"

run_one() {
  local condition="$1" shard="$2" status=0
  bash "$resume" "$selection" "$output" "$condition" "$worker" "$render" \
    "${shards[$shard]}" "remainder701_pair45_shard${shard}_r18fallback67" 20 || status=$?
  printf '%s\tpair45_fallback67\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$(date -Is)" "$condition" "$shard" "$status" "${shards[$shard]}" "$worker" "$render" \
    >> "$status_file"
  test "$status" -eq 0
}

for shard in "${shard_ids[@]}"; do
  # All pair45 shard ids are odd, preserving r17's correct-then-baseline order.
  for condition in correct baseline; do
    run_one "$condition" "$shard"
  done
done

date -Is > "$output/pair45_fallback67_completed_at.txt"
printf 'ObjectNav CPL remainder701 pair45 fallback on GPU6/7: COMPLETE\n'
