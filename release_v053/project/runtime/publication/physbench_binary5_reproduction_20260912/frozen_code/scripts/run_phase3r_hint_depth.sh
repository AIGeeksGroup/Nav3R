#!/usr/bin/env bash
set -euo pipefail

# Phase-3q isolates the sparse hint path plus depth head as the useful early
# geometry branch. Keep the camera and point heads frozen, and use dense
# checkpoints to find whether this branch can cross the strict 2% improvement
# gate without sacrificing completeness, normals, pose, or absolute scale.
export PHASE3N_SEED="${1:-42}"
export PHASE3N_STEPS=100
export PHASE3N_CHECKPOINT_INTERVAL=25
export PHASE3N_VARIANT=phase3r_hint_depth
export PHASE3N_FREEZE_MODE=hint_depth
export PHASE3N_REQUIRE_METRIC_ANCHORED=true
export PHASE3N_COVERAGE_WEIGHT=0.10
export PHASE3N_COVERAGE_NORMALIZATION=origin_scale
export PHASE3N_POSE_SCALE_DRIFT_WEIGHT=0.0
export PHASE3N_POSE_GLOBAL_SCALE_WEIGHT=0.50
export PHASE3N_DEPTH_GLOBAL_SCALE_WEIGHT=0.10
export PHASE3N_SURFACE_NORMAL_WEIGHT=0.05
export PHASE3N_ANTI_FORGETTING_WEIGHT=0.001
export PHASE3N_LEARNING_RATE=1e-5

exec bash scripts/run_phase3n_deterministic_checkpoint_pilot.sh
