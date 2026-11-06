#!/bin/bash
set -u
W=$1; R=$2/pack; L=$R/lists_b; X=$R/stage3/release_v050; mkdir -p $X/tier1b $X/manifests_b $R/log_b
cd $W
one() { s=$1; out=$X/tier1b/$s.tar.zst
  tar --format=gnu --no-recursion --null -T $L/$s.list0 -cf - 2>$R/log_b/$s.err | zstd -q -T8 -6 -f -o $out
  a=("${PIPESTATUS[@]}")
  xargs -0 -a $L/$s.list0 -P 4 -n 200 sha256sum 2>>$R/log_b/$s.err | zstd -q -T2 -f -o $X/manifests_b/$s.files.sha256.zst
  got=$(zstd -dcq $out | tar -tf - | wc -l)
  echo "$s tar=${a[0]} zstd=${a[1]} bytes=$(stat -c %s $out) got=$got err=$(wc -l < $R/log_b/$s.err)" >> $R/log_b/done.txt
}
export -f one; export W R L X
ls $L/*.list0 | xargs -n1 basename | sed 's/.list0$//' | xargs -P 3 -I{} bash -c 'one {}'
echo PACK_1B_DONE >> $R/log_b/done.txt
