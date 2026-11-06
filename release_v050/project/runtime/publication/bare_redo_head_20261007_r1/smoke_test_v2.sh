#!/usr/bin/env bash
# REDO identity head v2: end-to-end CODE-PATH test on the 2-episode capture smoke (runs/smoke_cap_g4).  Results are
# meaningless (18 rows; partitions overridden to decision_index % 3 so every partition is populated); it only proves
# that pack (+G0', cross-checks) -> strict relabel -> trainer inputs -> UNCHANGED trainer (2 epochs, CPU, 3 seeds) ->
# median seed -> theta_D run end to end.  Writes only <pkg>/smoke/ (must not exist).
set -euo pipefail
PKG="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
R=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime
PY="$R/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
S="$PKG/smoke"
[ -e "$S" ] && { echo "refusing: $S exists" >&2; exit 2; }
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8
cd "$PKG"
mkdir -p "$S"
"$PY" pack_q_rows_v2.py --smoke --run-dirs "$R/publication/bare_redo_train_capture_20261007_r1/runs/smoke_cap_g4" --out "$S/qrows_smoke.pt" > "$S/pack.log" 2>&1 || { cat "$S/pack.log"; exit 1; }
"$PY" relabel_strict_v2.py "$S/qrows_smoke.pt" "$S/strict_labels" > "$S/relabel.log" 2>&1
"$PY" export_trainer_inputs_v2.py "$S/qrows_smoke.pt" "$S/trainer_inputs" --allow-smoke > "$S/export.log" 2>&1
TI="$S/trainer_inputs" STRICT="$S/strict_labels/strict_positives.json" OUT="$S/runs_strict" EPOCHS=2 GPU=cpu bash train_q_heads_v2.sh
"$PY" median_seed_v2.py "$S/runs_strict" "$S/strict_median_runs_smoke" --epochs 2 --strict "$S/strict_labels/strict_positives.json" --ti "$S/trainer_inputs" > "$S/median.log" 2>&1
"$PY" dec_override_calibration_v2.py "$S/dec_override_smoke.json" --ti "$S/trainer_inputs" --strict "$S/strict_labels/strict_positives.json" \
    --median-detail "$S/strict_median_runs_smoke_detail.json" --allow-smoke > "$S/dec_override.log" 2>&1
echo "SMOKE OK"; tail -1 "$S/dec_override.log"
