from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.summarize_input_camera_multiseed import _incremental_gate, _load, _sha256
from scripts.summarize_input_camera_multiseed_calibrated import (
    _calibrated_system_gate,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene-manifest", type=Path, required=True)
    parser.add_argument("--camera-policy", default="input_both")
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--same-policy-phase1", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    scenes = [
        line.strip()
        for line in args.scene_manifest.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    baseline, baseline_provenance = _load(args.baseline, scenes, None)
    phase1, phase1_provenance = _load(
        args.same_policy_phase1, scenes, args.camera_policy
    )
    candidate, candidate_provenance = _load(
        args.candidate, scenes, args.camera_policy
    )
    system_gate = _calibrated_system_gate(baseline, candidate, phase1)
    incremental_gate = _incremental_gate(phase1, candidate)
    raw_improvement = incremental_gate["relative_improvement"]
    material_raw_gain = max(raw_improvement["raw_acc"], raw_improvement["raw_comp"]) >= 0.005
    eligible = system_gate["passed"] and incremental_gate["passed"] and material_raw_gain
    output = {
        "status": "complete",
        "checkpoint": args.checkpoint,
        "camera_policy": args.camera_policy,
        "eligible": eligible,
        "system_gate": system_gate,
        "same_policy_phase1_incremental_gate": incremental_gate,
        "material_raw_gain_at_least_0_5_percent": material_raw_gain,
        "baseline_provenance": baseline_provenance,
        "same_policy_phase1_provenance": phase1_provenance,
        "candidate_provenance": candidate_provenance,
        "scene_manifest": str(args.scene_manifest),
        "scene_manifest_sha256": _sha256(args.scene_manifest),
        "official_test_set_used": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return 0 if eligible else 2


if __name__ == "__main__":
    raise SystemExit(main())
