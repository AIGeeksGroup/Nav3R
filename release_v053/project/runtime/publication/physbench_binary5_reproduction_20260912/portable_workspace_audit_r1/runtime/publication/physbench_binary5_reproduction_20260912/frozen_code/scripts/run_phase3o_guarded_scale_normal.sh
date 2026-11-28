#!/usr/bin/env bash
set -euo pipefail

# Deterministic reconstruction pilot designed from the phase3n checkpoint audit:
# preserve the useful early accuracy gain while blocking normal and scale collapse.
export PHASE3N_SEED="${1:-42}"
export PHASE3N_STEPS=200
export PHASE3N_CHECKPOINT_INTERVAL=50
export PHASE3N_VARIANT=phase3o_guarded_scale_normal
export PHASE3N_COVERAGE_WEIGHT=0.10
export PHASE3N_COVERAGE_NORMALIZATION=origin_scale
export PHASE3N_POSE_SCALE_DRIFT_WEIGHT=0.0
export PHASE3N_POSE_GLOBAL_SCALE_WEIGHT=0.10
export PHASE3N_DEPTH_GLOBAL_SCALE_WEIGHT=0.02
export PHASE3N_SURFACE_NORMAL_WEIGHT=0.05
export PHASE3N_ANTI_FORGETTING_WEIGHT=0.001
export PHASE3N_LEARNING_RATE=1e-5

exec bash scripts/run_phase3n_deterministic_checkpoint_pilot.sh
