#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
runtime="$root/runtime"
launcher="$root/code/scripts/launch_objectnav_v129_positive_mass_sharedtask_fusion_h100.sh"

export OBJECTNAV_V129_SHARED_TASK_ROOT="${OBJECTNAV_V136_SHARED_TASK_ROOT:-$runtime/ptv3/objectnav_v132_goal_prompt_positive_mass_rank64_seed20260826_20260818}"
export OBJECTNAV_V129_ALLOW_USER_APPROVED_SHARED_GROUND_SHORTFALL=1
export OBJECTNAV_V129_GPU42="${OBJECTNAV_V136_GPU42:-3}"
export OBJECTNAV_V129_GPU123="${OBJECTNAV_V136_GPU123:-7}"
export OBJECTNAV_V129_GPU777="${OBJECTNAV_V136_GPU777:-2}"
export OBJECTNAV_V129_STEPS="${OBJECTNAV_V136_STEPS:-6000}"
export OBJECTNAV_V129_SELECTION_INTERVAL="${OBJECTNAV_V136_SELECTION_INTERVAL:-1000}"

exec bash "$launcher"
