#!/usr/bin/env bash
set -euo pipefail

# Expanded, train-only ObjectNav collection used to fit the PTv3-to-MTU3D
# fusion.  The original v30 cache deliberately sampled one episode per HM3D
# train scene; that is useful for a chain audit but too small for fitting a
# causal fusion module.  V43 draws 600 official episodes with at most five
# per HM3D train scene, retaining substantially more scene and start/goal
# diversity.  The formal HM3D val split is never read by this launcher.
root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
export OBJECTNAV_V26_EXP_ROOT="${OBJECTNAV_V43_EXP_ROOT:-$root/runtime/objectnav_hm3d_v2/online_candidate_v43_mtu3d_official600_20260816}"
export OBJECTNAV_V26_EPISODE_COUNT="${OBJECTNAV_V43_EPISODE_COUNT:-600}"
export OBJECTNAV_V26_MAXIMUM_EPISODES_PER_SCENE="${OBJECTNAV_V43_MAXIMUM_EPISODES_PER_SCENE:-5}"
export OBJECTNAV_V26_SELECTION_CANDIDATES_PER_CATEGORY="${OBJECTNAV_V43_SELECTION_CANDIDATES_PER_CATEGORY:-500}"
export OBJECTNAV_V26_REJECTION_STATE_POLICY="${OBJECTNAV_V43_REJECTION_STATE_POLICY:-reset_recent_pair}"

exec bash "$root/code/scripts/run_online_candidate_collector_v26_h100.sh" "$@"
