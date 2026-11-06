#!/bin/bash
# Second pass after the restore gate: every directory in the project, and the physbench_envs top level the first pass left out.
set -eu
W=$1; R=$2/pack; X=$R/stage2/release_v050; mkdir -p $X/tier4 $X/extra
cd $W
find . -maxdepth 1 -mindepth 1 -type d -printf '%P\0' > $R/topdirs.list0
find code runtime -path runtime/physbench_envs/envs -prune -o -path runtime/physbench_envs/hf_home -prune -o -path runtime/publication/release_prep_20261105_r1/restore_test -prune -o -path runtime/publication/release_prep_20261105_r1/pack -prune -o -type d -print0 > $R/dirs.list0
cat $R/topdirs.list0 $R/dirs.list0 | zstd -q -T4 -f -o $X/extra/all_dirs.list0.zst
python3 -c "import sys;print('directories recorded', open(sys.argv[1],'rb').read().count(bytes(1)))" $R/dirs.list0
tar --format=gnu --exclude=runtime/physbench_envs/envs --exclude=runtime/physbench_envs/hf_home --exclude=runtime/physbench_envs/archives --exclude=runtime/physbench_envs/sources --exclude=runtime/physbench_envs/pycache -cf - runtime/physbench_envs | zstd -q -T8 -6 -f -o $X/tier4/physbench_envs_misc.tar.zst
ls -la $X/tier4 $X/extra | grep -E 'zst' | cut -c25-
zstd -dcq $X/tier4/physbench_envs_misc.tar.zst | tar -tf - | grep -cE '(^|/)(\.netrc|\.git-credentials|\.env|id_rsa|id_ed25519|hosts\.yml|stored_tokens|token)$' || true
zstd -dcq $X/tier4/physbench_envs_misc.tar.zst | tar -tf - | wc -l
# apply to the current restored tree, as the updated restore script will
REST=$2/restore_test/root
zstd -dcq $X/tier4/physbench_envs_misc.tar.zst | tar -xf - -C $REST
cd $REST; zstd -dcq $X/extra/all_dirs.list0.zst | xargs -0 -n 2000 mkdir -p
ls -ld $REST/runtime/physbench_envs/torch_home | cut -c1-40
# keep the failed run for the record, then try again
mv $REST/runtime/publication/release_gate_r1 $REST/runtime/publication/release_gate_r1_failed_empty_dir
