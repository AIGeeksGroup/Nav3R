#!/usr/bin/env bash
# REDO identity head v2.1: tests of the multi-source packer on what exists now (sup145 not launched yet).  Writes only
# <pkg>/smoke_v2_1/ (must not exist).  Results are meaningless (code paths only).
#   A  count-only on the LIVE main capture (cap_train_chunk*), default --require-teacher
#   B0 main = ALL live cap_train_chunk* + the 2-episode smoke (runs/smoke_cap_g4) as sup stand-in: the smoke episodes
#      (train600 idx 0 / 300) are by now also complete in main chunks -> must FAIL with the cross-source hard error
#   B  2-source dry run, write mode: main = live cap_train_chunk02* (a subset without idx 0 / 300), second source = the
#      smoke as sup stand-in (same selection file -> allowed only because it is identical); then relabel_strict_v2_1 ->
#      export (v2, unchanged) -> UNCHANGED trainer 2 epochs CPU x 3 seeds -> median -> theta_D; big .pt files deleted after
#   C  cross-source duplicate: the smoke dir given as two sources -> must FAIL (identity complete in both sources)
set -euo pipefail
PKG="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
R=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime
M="$R/publication/bare_redo_train_capture_20261007_r1"
PY="$R/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
S="$PKG/smoke_v2_1"
[ -e "$S" ] && { echo "refusing: $S exists" >&2; exit 2; }
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8
cd "$PKG"; mkdir -p "$S"
echo "== A"; "$PY" pack_q_rows_v2_1.py --count-only --source "main=$M:cap_train_chunk*" --out "$S/A_count_main.pt" > "$S/A.log" 2>&1 || { tail -20 "$S/A.log"; exit 1; }
echo "== B0 (must fail)"
if "$PY" pack_q_rows_v2_1.py --smoke --count-only --source "main=$M:cap_train_chunk*" --source "sup=$M:smoke_cap_g4" --out "$S/B0_dup_real.pt" > "$S/B0.log" 2>&1; then
  echo "B0 did NOT fail" >&2; exit 1
fi
grep -q "COMPLETE in sources main and sup" "$S/B0.log" || { echo "B0 failed for another reason" >&2; tail -5 "$S/B0.log"; exit 1; }
echo "== B"; "$PY" pack_q_rows_v2_1.py --smoke --source "main=$M:cap_train_chunk02*" --source "sup=$M:smoke_cap_g4" --out "$S/B_qrows_2src.pt" > "$S/B_pack.log" 2>&1 || { tail -20 "$S/B_pack.log"; exit 1; }
"$PY" relabel_strict_v2_1.py "$S/B_qrows_2src.pt" "$S/B_strict_labels" > "$S/B_relabel.log" 2>&1
"$PY" export_trainer_inputs_v2.py "$S/B_qrows_2src.pt" "$S/B_trainer_inputs" --allow-smoke > "$S/B_export.log" 2>&1
TI="$S/B_trainer_inputs" STRICT="$S/B_strict_labels/strict_positives.json" OUT="$S/B_runs_strict" EPOCHS=2 GPU=cpu bash train_q_heads_v2.sh
"$PY" median_seed_v2.py "$S/B_runs_strict" "$S/B_strict_median_runs" --epochs 2 --strict "$S/B_strict_labels/strict_positives.json" --ti "$S/B_trainer_inputs" > "$S/B_median.log" 2>&1
"$PY" dec_override_calibration_v2.py "$S/B_dec_override.json" --ti "$S/B_trainer_inputs" --strict "$S/B_strict_labels/strict_positives.json" \
    --median-detail "$S/B_strict_median_runs_detail.json" --allow-smoke > "$S/B_dec_override.log" 2>&1
echo "== C (must fail)"
if "$PY" pack_q_rows_v2_1.py --smoke --count-only --source "a=$M:smoke_cap_g4" --source "b=$M:smoke_cap_g4" --out "$S/C_dup.pt" > "$S/C.log" 2>&1; then
  echo "C did NOT fail" >&2; exit 1
fi
grep -q "COMPLETE in sources a and b" "$S/C.log" || { echo "C failed for another reason" >&2; tail -5 "$S/C.log"; exit 1; }
rm -f "$S/B_qrows_2src.pt" "$S/B_trainer_inputs/frozen_features.pt" "$S/B_trainer_inputs/packed/pack_00.pt"   # cheap to rebuild (storage rule); shas kept in the reports
echo "SMOKE v2.1 OK"
