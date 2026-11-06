#!/bin/bash
# Stage 3: build the pack, remove the extracted inputs so nothing can fall back to them, unpack the pack alone, rerun all 33 sequences for both models, compare.
set -u
set -o pipefail
. /mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/trial/table2/full/full_env.sh
cd $T
ST=$T/pack_stage
PK=$T/table2_inputs.tar.zst
MF=$T/table2_inputs.files.sha256
[ -e $ST ] && { echo STOP_STAGE_EXISTS; exit 2; }
mkdir -p $ST
ledger F7_stage $PY -I $T/build_pack_stage.py $ST || { echo STOP_STAGE; exit 2; }
do_pack() { tar --sort=name --owner=0 --group=0 --numeric-owner --mtime='2026-11-06 00:00:00 UTC' --format=gnu -cf - -C $ST data README_PACK.txt | zstd -q -19 -T8 -o $PK; }
ledger F8_pack do_pack || { echo STOP_PACK; exit 3; }
do_manifest() { (cd $ST && find . -type f -printf '%P\0' | LC_ALL=C sort -z | xargs -0 sha256sum) > $MF; }
ledger F9_manifest do_manifest || { echo STOP_MANIFEST; exit 3; }
(cd $T && sha256sum table2_inputs.tar.zst > table2_inputs.tar.zst.sha256)
ls -la $PK $MF; cat $T/table2_inputs.tar.zst.sha256; wc -l $MF

echo "== remove extracted inputs and stage, then unpack the pack alone"
rm -rf $T/inputs $ST
[ ! -e $T/inputs ] && echo "inputs removed"
mkdir -p $T/pack_test
do_unpack() { zstd -dcq $PK | tar -xf - -C $T/pack_test; }
ledger F10_unpack do_unpack || { echo STOP_UNPACK; exit 4; }
do_check() { (cd $T/pack_test && sha256sum -c --quiet $MF); }
ledger F11_manifest_check do_check || { echo STOP_MANIFEST_CHECK; exit 4; }
echo "files in pack_test: $(find $T/pack_test -type f | wc -l); zero-byte: $(find $T/pack_test -type f -size 0 | wc -l); du: $(du -sh $T/pack_test | cut -f1)"

free=$(nvidia-smi -i $GPU --query-gpu=memory.free --format=csv,noheader,nounits)
echo "GPU $GPU free MiB $free"
[ "$free" -ge 34000 ] || { echo STOP_GPU_FREE; exit 5; }
bash $T/run_model.sh nav3r $T/pack_test $T/pack_run/nav3r F12 &
a=$!
bash $T/run_model.sh binary $T/pack_test $T/pack_run/binary F12 &
b=$!
wait $a; wait $b
ledger F13_pack_compare $PY -I $T/pack_compare.py
echo "== done"
