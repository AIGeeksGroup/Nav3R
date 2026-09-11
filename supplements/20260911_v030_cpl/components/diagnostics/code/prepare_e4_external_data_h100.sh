#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
bundle="$root/runtime/publication/icra2027_v011_new_experiments_20260831"
archives="$bundle/remote_assets/e4/external_archives"
data="$bundle/remote_assets/e4/data"
manifest="$bundle/configs/nav3r_external_blind_v1.json"
validator="$bundle/code/validate_e4_external_inventory.py"
output="$bundle/remote_assets/e4/external_data_inventory_audit.json"
log="$bundle/remote_assets/e4/external_data_extraction.log"
python="$root/runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"

test ! -e "$data/7scenes"
test ! -e "$data/neural_rgbd"
for required in "$archives/7scenes.tar.gz" "$archives/neural_rgbd.tar.gz" "$manifest" "$validator"; do test -f "$required"; done
printf '%s  %s\n' \
  66b05f2aa52ca517fff2bd565371e2987d045b46f643a583c0887171e317f484 "$archives/7scenes.tar.gz" \
  d226569c1473882ef076b883b684688cb2d116c92b0b337f5a4768d1f979a318 "$archives/neural_rgbd.tar.gz" \
  | sha256sum --check --strict
test "$(sha256sum "$manifest" | awk '{print $1}')" = 7dec5cad207be8a42220f461e782b7fae8b5756cad7c4883488b6b12628d3046
"$python" -m py_compile "$validator"
mkdir -p "$data"
date -Is > "$bundle/remote_assets/e4/external_data_extraction_launched_at.txt"

{
  echo 'extracting 7scenes frozen sequences'
  ionice -c2 -n7 nice -n 10 tar -xzf "$archives/7scenes.tar.gz" -C "$data" \
    7scenes/chess/TestSplit.txt 7scenes/chess/seq-03 7scenes/chess/seq-05 \
    7scenes/fire/TestSplit.txt 7scenes/fire/seq-03 7scenes/fire/seq-04 \
    7scenes/heads/TestSplit.txt 7scenes/heads/seq-01 \
    7scenes/office/TestSplit.txt 7scenes/office/seq-02 7scenes/office/seq-06 7scenes/office/seq-07 7scenes/office/seq-09 \
    7scenes/pumpkin/TestSplit.txt 7scenes/pumpkin/seq-01 7scenes/pumpkin/seq-07 \
    7scenes/redkitchen/TestSplit.txt 7scenes/redkitchen/seq-03 7scenes/redkitchen/seq-04 7scenes/redkitchen/seq-06 7scenes/redkitchen/seq-12 7scenes/redkitchen/seq-14 \
    7scenes/stairs/TestSplit.txt 7scenes/stairs/seq-01 7scenes/stairs/seq-04

  echo 'extracting NRGBD frozen sequences'
  ionice -c2 -n7 nice -n 10 tar -xzf "$archives/neural_rgbd.tar.gz" -C "$data" \
    neural_rgbd/breakfast_room neural_rgbd/complete_kitchen neural_rgbd/green_room \
    neural_rgbd/grey_white_room neural_rgbd/kitchen neural_rgbd/morning_apartment \
    neural_rgbd/staircase neural_rgbd/thin_geometry neural_rgbd/whiteroom

  "$python" "$validator" \
    --manifest "$manifest" \
    --root-7scenes "$data/7scenes" \
    --root-nrgbd "$data/neural_rgbd" \
    --output "$output"
  jq -e '.status == "passed" and .observed_sequence_count == 27' "$output" >/dev/null
  du -sb "$data/7scenes" "$data/neural_rgbd"
  date -Is > "$bundle/remote_assets/e4/external_data_extraction_completed_at.txt"
  echo 'E4 external data preparation: COMPLETE'
} > "$log" 2>&1
