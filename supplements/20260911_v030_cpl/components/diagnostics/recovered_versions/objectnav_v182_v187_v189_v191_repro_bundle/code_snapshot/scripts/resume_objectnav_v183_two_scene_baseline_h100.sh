#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/runtime/staging/v183_active_class_safe_20260823/code"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
selection="$runtime/objectnav_hm3d_v2/formal_v30_heldout390_20260816/selection.json"
task="$runtime/ptv3/objectnav_v132_goal_prompt_positive_mass_rank64_seed20260826_20260818/best_objectnav_task_adapter.pt"
adapter="$runtime/ptv3/objectnav_v182_layer34_gate_formal_r2_seed123_20260823/best_adapter_v182.pt"
out="$runtime/objectnav_hm3d_v2/v183_active_class_safe_two_scene_r1_20260823"

test -d "$out/correct/rollout"
if find "$out/baseline" -type f -print -quit 2>/dev/null | grep -q .; then
  printf 'baseline recovery refuses a non-empty baseline directory\n' >&2
  exit 2
fi
"$python" - "$out/correct/rollout" <<'PY'
import json,pathlib,sys
root=pathlib.Path(sys.argv[1])
rows=[json.loads(x) for p in root.glob('records_*.jsonl') for x in p.read_text().splitlines() if x]
assert len(rows)==2 and all(r.get('status')=='complete' for r in rows)
assert all(pathlib.Path(r['video']).is_file() and pathlib.Path(r['video']).stat().st_size>1000 for r in rows)
PY

OBJECTNAV_V26_CODE_ROOT="$code" \
OBJECTNAV_V26_EVAL_SELECTION="$selection" OBJECTNAV_V26_EVAL_SPLIT=val \
OBJECTNAV_V26_EVAL_ROOT="$out/baseline" OBJECTNAV_V26_POINT_CONTROL=none \
OBJECTNAV_V26_TASK_ADAPTER="$task" \
  bash "$code/scripts/run_objectnav_v26_eval_h100.sh" \
    mtu3d_baseline "$adapter" "${OBJECTNAV_V183_BASELINE_GPU:-4}" 200,203 rollout \
    >"$out/logs/baseline_resume_r1.log" 2>&1

"$python" "$code/scripts/analyze_objectnav_v183_two_scene.py" \
  --root "$out" --preregistration "$out/preregistration.json" \
  --output "$out/analysis.json" >"$out/analysis.stdout.json"
printf 'ObjectNav v183 missing baseline resumed and paired analysis complete\n'
