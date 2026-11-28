#!/bin/bash
# Fresh restore from the new pinned revision, link public files, then episode 765.
R=$1; cd $R/restore_test
rm -rf root
HF=$HOME/.local/bin/hf HF_TOKEN_PATH=$HOME/.config/nav3r_release_hf/token HF_HUB_DISABLE_PROGRESS_BARS=1 bash $R/pack/restore_from_hf.sh $R/restore_test/root > restore.out 2>&1
grep -q RESTORE_OK restore.out || { echo FINAL_RESTORE_FAILED; exit 1; }
du -sh root > restore.size
bash gate_run.sh 4 > gate.out 2>&1
echo FINAL_GATE_EXIT $?
