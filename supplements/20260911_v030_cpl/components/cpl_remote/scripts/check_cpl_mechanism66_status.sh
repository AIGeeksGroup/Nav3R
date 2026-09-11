#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
runtime="$root/runtime"
cpl="$runtime/staging/objectnav_v187_v189_v191_cpl_20260901"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
tool="$cpl/scripts/cpl_missing_indices.py"
selection="$cpl/selections/v187_cpl_val36_balanced66.json"
v187="$runtime/objectnav_hm3d_v2/v187_cpl_val36_balanced66_r1_20260901"
v189="$runtime/objectnav_hm3d_v2/v189_cpl_val36_ablation66_r1_20260901"

printf 'CONTROLLER\n'
pgrep -af 'run_cpl_mechanism66_(gpu4_7_r7|single_r11).sh' || true
printf 'ROLLOUT_SLOTS alive='
pgrep -fc 'physbench-objectnav-mtu3d/bin/python3.10 .*/mtu3d_objectnav_worker.py' || true

for condition in baseline correct coordinate; do
  missing="$($python "$tool" --selection "$selection" --condition-root "$v187/$condition" --indices 0-65)"
  if [[ -z "$missing" ]]; then complete=66; else
    complete="$($python -c 'import sys; s=sys.argv[1]; n=0 if not s else sum((int(b)-int(a)+1 if "-" in p else 1) for p in s.split(",") for a,b in [p.split("-",1) if "-" in p else (p,p)]); print(66-n)' "$missing")"
  fi
  printf 'PROGRESS %s=%s/66 missing=%s\n' "$condition" "$complete" "${missing:-none}"
done
for condition in ptv3_zero wrong_scene_1 wrong_scene_2 wrong_scene_3 raw_rgbd semantic_shuffle semantic_zero; do
  missing="$($python "$tool" --selection "$selection" --condition-root "$v189/$condition" --indices 0-65)"
  if [[ -z "$missing" ]]; then complete=66; else
    complete="$($python -c 'import sys; s=sys.argv[1]; n=0 if not s else sum((int(b)-int(a)+1 if "-" in p else 1) for p in s.split(",") for a,b in [p.split("-",1) if "-" in p else (p,p)]); print(66-n)' "$missing")"
  fi
  printf 'PROGRESS %s=%s/66 missing=%s\n' "$condition" "$complete" "${missing:-none}"
done

printf 'PRIMARY_FLAGS\n'
for flag in "$v189/primary_ready_pair45_r7.flag" "$v189/primary_ready_pair67_r7.flag" \
  "$v189/primary_controls_complete_r7.flag" "$v189/primary_controls_complete_r11.flag"; do
  if [[ -s "$flag" ]]; then printf '%s %s\n' "$(basename "$flag")" "$(cat "$flag")"; fi
done
printf 'ATTEMPT_FAILURES\n'
find "$v187/resume" "$v189/resume" -type f \( -name '*r7*attempt_status.tsv' -o -name '*r11*attempt_status.tsv' \) -print0 2>/dev/null \
  | xargs -0 -r grep -H -v $'\t0\t' || true
printf 'RECENT_CRITICAL_ERRORS\n'
find "$v187/logs" "$v189/logs" -type f \( -name '*r7*.log' -o -name '*r11*.log' \) -mmin -45 -print0 2>/dev/null \
  | xargs -0 -r grep -H -E 'Traceback|CUDA out of memory|CubeMap|Assertion|Segmentation fault' | tail -n 20 || true
printf 'GPU\n'
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits
printf 'METRICS_READ_OR_USED=false\n'
