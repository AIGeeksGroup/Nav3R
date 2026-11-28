#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
stage="$root/runtime/staging/v170_early_ptv3_token_srt_20260821"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
selection="$runtime/objectnav_hm3d_v2/formal_v30_heldout390_20260816/selection.json"
source="$runtime/ptv3/objectnav_v172_onpolicy_trust_smoke_r6_source_panel_seed777_20260821"
adapter="$source/best_adapter_v172.pt"
report="$source/training_report.json"
task="$runtime/ptv3/objectnav_v132_goal_prompt_positive_mass_rank64_seed20260826_20260818/best_objectnav_task_adapter.pt"
out="$runtime/objectnav_hm3d_v2/v175_bounded_source_two_scene_r2_20260821"
prereg="$out/preregistration.json"
amendment="$out/preregistration_amendment_r1.json"
indices=200,203

for file in "$selection" "$adapter" "$report" "$task" "$prereg"; do test -s "$file"; done
test ! -e "$amendment"
test "$(find "$out/baseline" -name 'records_*.jsonl' -exec cat {} + | wc -l)" -eq 2
test "$(find "$out/correct" -name 'records_*.jsonl' -exec cat {} + | wc -l)" -eq 0
stderr="$(find "$out/correct" -name '*.worker.stderr.log' | head -1)"
test -s "$stderr"
grep -Fq "v172 batch lacks online decision index" "$stderr"

"$python" - "$amendment" "$prereg" "$stderr" "$stage/scripts/mtu3d_objectnav_worker.py" <<'PY'
import hashlib,json,pathlib,sys
target,prereg,stderr,worker=map(pathlib.Path,sys.argv[1:])
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''): h.update(block)
 return h.hexdigest()
original=json.loads(prereg.read_text())
old=original['code_sha256']['scripts/mtu3d_objectnav_worker.py']
new=sha(worker)
if old == new: raise RuntimeError('worker fix SHA did not change')
payload={
 'schema':'nav3r-objectnav-v175-preregistration-amendment/v1',
 'created_before_recovered_correct_outcomes':True,
 'failure_class':'implementation_missing_runtime_decision_index',
 'root_cause':'online candidate batch omitted the current request decision_index required by the frozen v172 source; cached training batches already contained it',
 'semantic_fix':'attach current zero-based runtime decision_index to v166/v172 only; no teacher label and no previous-state value',
 'baseline_completed_before_fix':True,'baseline_completed_episode_count':2,
 'correct_completed_episode_count_before_fix':0,
 'model_data_protocol_or_threshold_changed':False,
 'recovery_scope':'correct_arm_only_gpu5',
 'original_preregistration_sha256':sha(prereg),
 'failed_worker_stderr_sha256':sha(stderr),
 'old_worker_sha256':old,'new_worker_sha256':new,
}
target.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')
PY

OBJECTNAV_V26_CODE_ROOT="$stage" \
OBJECTNAV_V26_EVAL_SELECTION="$selection" OBJECTNAV_V26_EVAL_SPLIT=val \
OBJECTNAV_V26_EVAL_ROOT="$out/correct" OBJECTNAV_V26_POINT_CONTROL=none \
OBJECTNAV_V26_TASK_ADAPTER="$task" OBJECTNAV_V26_ADAPTER_REPORT="$report" \
OBJECTNAV_V175_BOUNDED_SOURCE_PILOT=1 \
  bash "$stage/scripts/run_objectnav_v26_eval_h100.sh" \
    nav3r_zplusm_mtu3d "$adapter" 5 "$indices" rollout \
    >"$out/logs/correct_recovery_r1.log" 2>&1

"$python" "$stage/scripts/analyze_objectnav_v175_two_scene.py" \
  --root "$out" --preregistration "$prereg" --amendment "$amendment" \
  --output "$out/analysis.json" >"$out/analysis.stdout.json"
printf 'ObjectNav v175 r2 correct recovery and analysis: COMPLETE\n'
