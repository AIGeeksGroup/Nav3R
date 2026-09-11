#!/usr/bin/env bash
set -euo pipefail

# Single-variable follow-up to phase3o: retain its geometry/normal settings and
# strengthen only the two absolute metric-scale objectives. Dense checkpoints
# capture the narrow useful region observed before 100-step degradation.
export PHASE3N_SEED="${1:-42}"
export PHASE3N_STEPS=100
export PHASE3N_CHECKPOINT_INTERVAL=25
export PHASE3N_VARIANT=phase3p_scale_strength
export PHASE3N_COVERAGE_WEIGHT=0.10
export PHASE3N_COVERAGE_NORMALIZATION=origin_scale
export PHASE3N_POSE_SCALE_DRIFT_WEIGHT=0.0
export PHASE3N_POSE_GLOBAL_SCALE_WEIGHT=0.50
export PHASE3N_DEPTH_GLOBAL_SCALE_WEIGHT=0.10
export PHASE3N_SURFACE_NORMAL_WEIGHT=0.05
export PHASE3N_ANTI_FORGETTING_WEIGHT=0.001
export PHASE3N_LEARNING_RATE=1e-5

exec bash scripts/run_phase3n_deterministic_checkpoint_pilot.sh
