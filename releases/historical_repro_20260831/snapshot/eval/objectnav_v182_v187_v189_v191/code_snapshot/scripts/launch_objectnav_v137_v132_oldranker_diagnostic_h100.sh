#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
runtime="$root/runtime"
launcher="$root/code/scripts/launch_objectnav_v120_sharedtask_groundonly_three_seeds_h100.sh"

export OBJECTNAV_V120_SHARED_TASK_ROOT="${OBJECTNAV_V137_SHARED_TASK_ROOT:-$runtime/ptv3/objectnav_v132_goal_prompt_positive_mass_rank64_seed20260826_20260818}"
export OBJECTNAV_V120_ALLOW_USER_APPROVED_SHARED_GROUND_SHORTFALL=1
export OBJECTNAV_V120_GPU42="${OBJECTNAV_V137_GPU42:-0}"
export OBJECTNAV_V120_GPU123="${OBJECTNAV_V137_GPU123:-5}"
export OBJECTNAV_V120_GPU777="${OBJECTNAV_V137_GPU777:-6}"
export OBJECTNAV_V120_STEPS="${OBJECTNAV_V137_STEPS:-6000}"
export OBJECTNAV_V120_SELECTION_INTERVAL="${OBJECTNAV_V137_SELECTION_INTERVAL:-1000}"

exec bash "$launcher"
