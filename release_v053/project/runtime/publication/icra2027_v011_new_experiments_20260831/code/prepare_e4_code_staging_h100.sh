#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
bundle="$root/runtime/publication/icra2027_v011_new_experiments_20260831"
base="$root/code"
external_overlay="$bundle/code/e4_external_overlay"
hm3d_overlay="$bundle/code/e4_hm3d_frozen_overlay"
staging_root="$root/runtime/staging/icra_v011_e4_formal_20260831"
external="$staging_root/external_phase3aq"
hm3d="$staging_root/hm3d_phase3am_frozen"

test ! -e "$staging_root"
for required in \
  "$base/nav3r/eval/out_of_domain_mv_recon.py" \
  "$base/nav3r/eval/common.py" \
  "$base/stream3r/models/stream3r.py" \
  "$external_overlay/nav3r/eval/common.py" \
  "$external_overlay/nav3r/eval/confidence_intervention.py" \
  "$hm3d_overlay/original_paths.sha256" \
  "$hm3d_overlay/nav3r/eval/common.py" \
  "$hm3d_overlay/nav3r/eval/confidence_intervention.py"; do
  test -f "$required"
done

test "$(sha256sum "$base/nav3r/eval/out_of_domain_mv_recon.py" | awk '{print $1}')" = 159b2350daf20d6377acbaad708b4ea04dc6b74a03fe4d1ed27e80f103acc571
test "$(sha256sum "$base/nav3r/eval/common.py" | awk '{print $1}')" = d55377feb01f297aa404d57cafec900024e0d34ea4cfa35af2a85c9eae46d880
test "$(sha256sum "$base/stream3r/models/stream3r.py" | awk '{print $1}')" = 3a3debe011d7239d8f35a5aded7a3fecbacd327e9f30addb585ceded2d0fe75b
test "$(sha256sum "$external_overlay/nav3r/eval/common.py" | awk '{print $1}')" = bbc710fef77409c25d11e23efcef6fc5acc19a287b1d94e4358bb26090436937
test "$(sha256sum "$external_overlay/nav3r/eval/confidence_intervention.py" | awk '{print $1}')" = b72ba76a2307dcbf0cb2106a95111447f91a55e9d1583e174e81d80f86152615
test "$(sha256sum "$hm3d_overlay/nav3r/eval/common.py" | awk '{print $1}')" = eaf067547bd985c934a018df228e9cdaaa4ac8232639754e59091cad03c6adf1
test "$(sha256sum "$hm3d_overlay/nav3r/eval/confidence_intervention.py" | awk '{print $1}')" = b72ba76a2307dcbf0cb2106a95111447f91a55e9d1583e174e81d80f86152615

(
  cd "$hm3d_overlay"
  grep -v '  nav3r/eval/common.py$' original_paths.sha256 | sha256sum --check --strict
)

mkdir -p "$external" "$hm3d"
cp -a --reflink=auto "$base/." "$external/"
cp -a --reflink=auto "$base/." "$hm3d/"
cp -a "$external_overlay/." "$external/"
cp -a "$hm3d_overlay/." "$hm3d/"

test "$(sha256sum "$external/nav3r/eval/out_of_domain_mv_recon.py" | awk '{print $1}')" = 159b2350daf20d6377acbaad708b4ea04dc6b74a03fe4d1ed27e80f103acc571
test "$(sha256sum "$external/nav3r/eval/common.py" | awk '{print $1}')" = bbc710fef77409c25d11e23efcef6fc5acc19a287b1d94e4358bb26090436937
test "$(sha256sum "$hm3d/nav3r/eval/in_domain.py" | awk '{print $1}')" = d566d6f4d744d601c97cb42c9b84e366f5bcf6edb129fe34c840b66fe8549a6c
test "$(sha256sum "$hm3d/nav3r/eval/common.py" | awk '{print $1}')" = eaf067547bd985c934a018df228e9cdaaa4ac8232639754e59091cad03c6adf1
test "$(sha256sum "$hm3d/stream3r/models/stream3r.py" | awk '{print $1}')" = 639dcc4b918ee3adf1f0b133aaca73b1f8a0951caef7128223303cb2be1410b0

sha256sum \
  "$external/nav3r/eval/out_of_domain_mv_recon.py" \
  "$external/nav3r/eval/common.py" \
  "$external/nav3r/eval/confidence_intervention.py" \
  "$hm3d/nav3r/eval/in_domain.py" \
  "$hm3d/nav3r/eval/common.py" \
  "$hm3d/nav3r/eval/confidence_intervention.py" \
  "$hm3d/stream3r/models/stream3r.py" \
  > "$staging_root/code_sha256s.txt"
date -Is > "$staging_root/prepared_at.txt"
printf 'E4 isolated source staging: COMPLETE\n'
