#!/bin/bash
# Pack the five shards skipped by the name collision, under tier-unique log and manifest names, and the three conda history files.
set -u
W=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
R=$W/runtime/publication/release_prep_20261105_r1/pack
ST=$R/stage/release_v050; L=$R/lists; LOG=$R/log
cd $W
one() {
  t=$1; s=$2; list=$L/tier$t/$s.list0; out=$ST/tier$t/$s.tar.zst
  tar --format=gnu --no-recursion --null -T $list -cf - 2>$LOG/t$t.$s.tar.err | zstd -q -T8 -6 -f -o $out
  a=("${PIPESTATUS[@]}")
  xargs -0 -a $list -P 4 -n 200 sha256sum 2>>$LOG/t$t.$s.sha.err | zstd -q -T2 -f -o $ST/manifests/t$t.$s.files.sha256.zst
  want=$(python3 -c "import sys;print(open(sys.argv[1],'rb').read().count(bytes(1)))" $list); got=$(zstd -dcq $out | tar -tf - | wc -l)
  echo "tar=${a[0]} zstd=${a[1]} bytes=$(stat -c %s $out) want=$want got=$got" > $LOG/t$t.$s.done
}
export -f one; export W R ST L LOG
printf '%s\n' '2 small_packages.000' '3 small_packages.000' '3 bare_active_und_abl_conf360_20261019_r1' '3 bare_redo_und_route_20261007_r1' '3 bare_und_fixed_abl_ext360_20261019_r1' | xargs -P 3 -L 1 bash -c 'one "$0" "$1"'
tar --format=gnu -cf - runtime/physbench_envs/envs/physbench-objectnav-habitat39/conda-meta/history runtime/physbench_envs/envs/physbench-objectnav-mtu3d/conda-meta/history -C /mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju miniconda3/envs/physbench-objectnav-main/conda-meta/history 2>$LOG/conda_history.tar.err | zstd -q -f -o $ST/tier4/conda_history_files.tar.zst
echo "tar=${PIPESTATUS[0]}" > $LOG/conda_history.done
echo FIX_DONE > $LOG/fix.flag
