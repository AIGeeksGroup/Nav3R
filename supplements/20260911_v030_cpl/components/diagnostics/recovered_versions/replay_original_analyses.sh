#!/usr/bin/env bash
set -euo pipefail

recovery=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication/recovery_v182_v191_20260831
python=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/miniconda3/envs/physbench-objectnav-main/bin/python
output="$recovery/audits/replays"
mkdir -p "$output"
v191_original_root="$(readlink -f "$recovery/original_runs/v191_fresh320_full386")"

"$python" "$recovery/code/v187_formal/code/scripts/analyze_objectnav_v187_state_synced_confirmatory66.py" \
  --root "$recovery/original_runs/v187_main66" \
  --selection "$recovery/original_runs/v187_main66/selection.json" \
  --preregistration "$recovery/original_runs/v187_main66/preregistration.json" \
  --output "$output/v187_main_analysis.json" \
  > "$output/v187_main_analysis.stdout.json"

"$python" "$recovery/code/v187_formal/code/scripts/analyze_objectnav_v187_state_synced_coordinate66.py" \
  --main-root "$recovery/original_runs/v187_main66" \
  --control-root "$recovery/original_runs/v187_coordinate66" \
  --selection "$recovery/original_runs/v187_coordinate66/selection.json" \
  --preregistration "$recovery/original_runs/v187_coordinate66/preregistration.json" \
  --output "$output/v187_coordinate_analysis.json" \
  > "$output/v187_coordinate_analysis.stdout.json"

"$python" "$recovery/code/v189/analyze_objectnav_v189_v187_full_ablation66.py" \
  --main-root "$recovery/original_runs/v187_main66" \
  --coordinate-root "$recovery/original_runs/v187_coordinate66" \
  --control-root "$recovery/original_runs/v189_ablation66" \
  --selection "$recovery/original_runs/v189_ablation66/selection.json" \
  --preregistration "$recovery/original_runs/v189_ablation66/preregistration.json" \
  --output "$output/v189_analysis.json" \
  > "$output/v189_analysis.stdout.json"

"$python" "$recovery/code/v191/analyze_objectnav_v191_full386.py" \
  --new-root "$v191_original_root" \
  --fresh-selection "$v191_original_root/selection_fresh320.json" \
  --full-selection "$v191_original_root/selection_full386.json" \
  --prior-selection "$v191_original_root/selection_prior66.json" \
  --prior-main-root "$recovery/original_runs/v187_main66" \
  --prior-control-root "$recovery/original_runs/v189_ablation66" \
  --preregistration "$v191_original_root/preregistration.json" \
  --output "$output/v191_analysis.json" \
  > "$output/v191_analysis.stdout.json"

"$python" - "$recovery" "$output" <<'PY'
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import sys

recovery = Path(sys.argv[1])
output = Path(sys.argv[2])
pairs = {
    "v187_main": (
        recovery / "original_runs/v187_main66/analysis.json",
        output / "v187_main_analysis.json",
    ),
    "v187_coordinate": (
        recovery / "original_runs/v187_coordinate66/analysis.json",
        output / "v187_coordinate_analysis.json",
    ),
    "v189": (
        recovery / "original_runs/v189_ablation66/analysis.json",
        output / "v189_analysis.json",
    ),
    "v191": (
        recovery / "original_runs/v191_fresh320_full386/analysis.json",
        output / "v191_analysis.json",
    ),
}

def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

report = {"schema": "nav3r-original-analysis-replay/v1", "comparisons": {}}
for name, (archived, replayed) in pairs.items():
    archived_json = json.loads(archived.read_text(encoding="utf-8"))
    replayed_json = json.loads(replayed.read_text(encoding="utf-8"))
    item = {
        "archived_path": str(archived),
        "replayed_path": str(replayed),
        "archived_sha256": digest(archived),
        "replayed_sha256": digest(replayed),
        "byte_exact": archived.read_bytes() == replayed.read_bytes(),
        "json_exact": archived_json == replayed_json,
        "archived_status": archived_json.get("status"),
        "replayed_status": replayed_json.get("status"),
    }
    report["comparisons"][name] = item
report["passed"] = all(
    item["json_exact"] and item["replayed_status"] == "passed"
    for item in report["comparisons"].values()
)
(output / "replay_audit.json").write_text(
    json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
)
print(json.dumps(report, ensure_ascii=False, indent=2))
raise SystemExit(0 if report["passed"] else 1)
PY
