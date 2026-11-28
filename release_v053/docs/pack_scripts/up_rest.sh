#!/bin/bash
# Upload tiers 4, 2, 3 to the private archive, one commit per tier, stopping at the first failure.
R=$1/pack; cd $R
export HF_TOKEN_PATH=$HOME/.config/nav3r_release_hf/token HF_HUB_DISABLE_PROGRESS_BARS=1
PY=~/.hf-cli/venv/bin/python
$PY -I make_archive_repo.py || { echo REPO_NOT_PRIVATE; exit 3; }
$PY -I upload_folder.py ZplusM/Nav3R-archive dataset $R/stage/release_v050/manifests release_v050/manifests 'Add per-file sha256 manifests' $R/receipts/archive_manifests.json 2>&1 | tail -3
for t in 4 2 3; do
  echo "=== tier $t $(date +%T)"
  $PY -I upload_folder.py ZplusM/Nav3R-archive dataset $R/stage/release_v050/tier$t release_v050/tier$t "Add v050 tier $t archive" $R/receipts/archive_tier$t.json 2>&1 | tail -4 | cut -c1-300
  grep -q '"mismatched": \[\]' $R/receipts/archive_tier$t.json 2>/dev/null || { echo "STOP tier $t"; exit 4; }
done
echo ALL_UPLOADED $(date +%T)
