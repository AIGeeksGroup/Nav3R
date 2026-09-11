#!/usr/bin/env bash
set -euo pipefail

ROOT=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
RUNTIME="$ROOT/runtime"
EXP="$RUNTIME/objectnav_hm3d_v2/v179_global_semantic_b64_large66_r2_20260822"
SOURCE_SELECTION="$RUNTIME/staging/v179_global_semantic_b64_large_objectnav_20260822/selection_large66_v16_compatible.json"
SOURCE_PREREGISTRATION="$RUNTIME/staging/v179_global_semantic_b64_large_objectnav_20260822/preregistration.json"
LAUNCHER="$RUNTIME/objectnav_hm3d_v2/formal_mtu3d_nav3r_ggf_v16_20260815/code_snapshot/run_objectnav_ggf_v16.sh"
EXPECTED_SELECTION_SHA256=3b83f0df74191430b0377a139868101ef685ce4b034e919e0f6ab34281a59515

mkdir -p "$EXP/controller/logs"
if [[ -e "$EXP/controller/started.tsv" ]]; then
  printf 'refusing duplicate launch: %s already exists\n' "$EXP/controller/started.tsv" >&2
  exit 2
fi

cp "$SOURCE_SELECTION" "$EXP/selection.json"
cp "$SOURCE_PREREGISTRATION" "$EXP/preregistration.json"
actual_selection_sha256="$(sha256sum "$EXP/selection.json" | awk '{print $1}')"
if [[ "$actual_selection_sha256" != "$EXPECTED_SELECTION_SHA256" ]]; then
  printf 'selection SHA mismatch: expected=%s actual=%s\n' \
    "$EXPECTED_SELECTION_SHA256" "$actual_selection_sha256" >&2
  exit 3
fi

declare -A expected_adapter_sha=(
  [42]=8b5900673461ccfdce00413563a983a38da480e1d73979dc33a93aafa96fe707
  [123]=ae602f9747d02f466926df03c0c0b506764c57e2b47d56e0f4ee0b5a52643526
  [777]=886e454edef9a947fa18b426c0197959af79ac62f42e109974e837ad21673e3c
)
for seed in 42 123 777; do
  adapter="$RUNTIME/ptv3/official_ovon_world_v10/seed${seed}/best_adapter.pt"
  actual="$(sha256sum "$adapter" | awk '{print $1}')"
  if [[ "$actual" != "${expected_adapter_sha[$seed]}" ]]; then
    printf 'adapter SHA mismatch seed=%s expected=%s actual=%s\n' \
      "$seed" "${expected_adapter_sha[$seed]}" "$actual" >&2
    exit 4
  fi
done

sha256sum \
  "$RUNTIME/physbench_ggf_v16/run_mtu3d_objectnav_ggf.py" \
  "$RUNTIME/physbench_ggf_v16/mtu3d_objectnav_worker.py" \
  "$EXP/selection.json" \
  "$RUNTIME/ptv3/official_ovon_world_v10/seed42/best_adapter.pt" \
  "$RUNTIME/ptv3/official_ovon_world_v10/seed123/best_adapter.pt" \
  "$RUNTIME/ptv3/official_ovon_world_v10/seed777/best_adapter.pt" \
  > "$EXP/controller/input_sha256s.txt"
nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu \
  --format=csv,noheader > "$EXP/controller/gpu_before_launch.csv"

indices_a="$(seq -s, 0 32)"
indices_b="$(seq -s, 33 65)"

launch() {
  local policy="$1" seed="$2" gpu="$3" indices="$4" tag="$5"
  local log="$EXP/controller/logs/${tag}.log"
  OBJECTNAV_EXP_ROOT="$EXP" \
  EXPECTED_SELECTION_FILE_SHA256="$EXPECTED_SELECTION_SHA256" \
    nohup bash "$LAUNCHER" "$policy" "$seed" "$gpu" "$indices" \
      > "$log" 2>&1 &
  local pid=$!
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$pid" "$tag" "$policy" "$seed" "$gpu" "$indices" \
    >> "$EXP/controller/started.tsv"
}

# Two independent shards per GPU. The experimental parameters remain identical
# to the frozen v16 protocol; concurrency only changes scheduling.
launch mtu3d_baseline       42  4 "$indices_a" baseline_a
launch nav3r_zplusm_mtu3d  123  4 "$indices_b" seed123_b
launch mtu3d_baseline       42  5 "$indices_b" baseline_b
launch nav3r_zplusm_mtu3d  777  5 "$indices_a" seed777_a
launch nav3r_zplusm_mtu3d   42  6 "$indices_a" seed42_a
launch nav3r_zplusm_mtu3d  777  6 "$indices_b" seed777_b
launch nav3r_zplusm_mtu3d   42  7 "$indices_b" seed42_b
launch nav3r_zplusm_mtu3d  123  7 "$indices_a" seed123_a

date -Is > "$EXP/controller/launched_at.txt"
printf 'launched 8 shards under %s\n' "$EXP"
cat "$EXP/controller/started.tsv"
