#!/usr/bin/env bash
set -euo pipefail

queue="${1:?usage: run_cpl_remainder701_queue_r17.sh pair67|pair45}"
root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
runtime="$root/runtime"
cpl="$runtime/staging/objectnav_v187_v189_v191_cpl_20260901"
resume="$cpl/scripts/run_cpl_condition_resume.sh"
selection="$cpl/selections/v191_cpl_remainder701.json"
amendment="$cpl/protocol/preregistration_amendment_r17_remainder701_execution.json"
output="$runtime/objectnav_hm3d_v2/v191_cpl_remainder701_val36_r1_20260905"

shards=("0-87" "88-175" "176-263" "264-350" "351-438" "439-526" "527-613" "614-700")
case "$queue" in
  pair67)
    worker=6; render=7; shard_ids=(0 2 4 6) ;;
  pair45)
    worker=4; render=5; shard_ids=(1 3 5 7) ;;
  *)
    printf 'unsupported queue: %s\n' "$queue" >&2
    exit 2 ;;
esac

for path in "$resume" "$selection" "$amendment"; do test -s "$path"; done
mkdir -p "$output/logs" "$output/resume"
cp "$selection" "$output/selection_remainder701.json"
cp "$amendment" "$output/"
status_file="$output/queue_status_r17_${queue}.tsv"
if [[ ! -s "$status_file" ]]; then
  printf 'timestamp\tqueue\tcondition\tshard\texit_code\tindices\n' > "$status_file"
fi
date -Is > "$output/${queue}_started_at.txt"
sha256sum "$selection" "$amendment" "$resume" "$cpl/scripts/run_cpl_remainder701_queue_r17.sh" \
  > "$output/formal_input_sha256s_r17_${queue}.txt"

run_one() {
  local condition="$1" shard="$2" status=0
  bash "$resume" "$selection" "$output" "$condition" "$worker" "$render" \
    "${shards[$shard]}" "remainder701_${queue}_shard${shard}_r17" 20 || status=$?
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$(date -Is)" "$queue" "$condition" \
    "$shard" "$status" "${shards[$shard]}" >> "$status_file"
  test "$status" -eq 0
}

for shard in "${shard_ids[@]}"; do
  if ((shard % 2 == 0)); then order="baseline correct"; else order="correct baseline"; fi
  for condition in $order; do run_one "$condition" "$shard"; done
done

date -Is > "$output/${queue}_completed_at.txt"
printf 'ObjectNav CPL remainder701 queue %s: COMPLETE\n' "$queue"
