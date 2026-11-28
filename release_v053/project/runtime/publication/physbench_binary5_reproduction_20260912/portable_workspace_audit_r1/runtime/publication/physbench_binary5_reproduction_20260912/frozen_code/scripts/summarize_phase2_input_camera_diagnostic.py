from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.summarize_input_camera_multiseed import _incremental_gate, _load, _sha256


def _improvement(reference: float, candidate: float, *, higher: bool = False) -> float:
    return (
        (candidate - reference) / max(abs(reference), 1e-12)
        if higher
        else (reference - candidate) / max(abs(reference), 1e-12)
    )


def _changes(reference: dict[str, float], candidate: dict[str, float]) -> dict[str, float]:
    keys = ("raw_acc", "raw_comp", "raw_nc", "metric_acc", "metric_comp", "metric_nc")
    return {
        key: _improvement(reference[key], candidate[key], higher=key.endswith("_nc"))
        for key in keys
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene-manifest", type=Path, required=True)
    parser.add_argument("--camera-policy", default="input_both")
    parser.add_argument("--original-baseline", type=Path, required=True)
    parser.add_argument("--phase1", type=Path, required=True)
    parser.add_argument("--phase2", type=Path, required=True)
    parser.add_argument("--phase3x", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    scenes = [
        line.strip()
        for line in args.scene_manifest.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    baseline, baseline_provenance = _load(args.original_baseline, scenes, None)
    phase1, phase1_provenance = _load(args.phase1, scenes, args.camera_policy)
    phase2, phase2_provenance = _load(args.phase2, scenes, args.camera_policy)
    phase3x, phase3x_provenance = _load(args.phase3x, scenes, args.camera_policy)

    phase2_vs_phase1_gate = _incremental_gate(phase1, phase2)
    phase2_vs_phase1 = _changes(phase1, phase2)
    phase3x_vs_phase2 = _changes(phase2, phase3x)
    phase2_material_raw_gain = max(
        phase2_vs_phase1["raw_acc"], phase2_vs_phase1["raw_comp"]
    ) >= 0.005
    phase2_is_better_parent = (
        phase2_vs_phase1_gate["passed"] and phase2_material_raw_gain
    )
    output = {
        "status": "complete",
        "camera_policy": args.camera_policy,
        "phase2_vs_original_baseline": _changes(baseline, phase2),
        "phase2_vs_same_policy_phase1": phase2_vs_phase1,
        "phase2_vs_same_policy_phase1_gate": phase2_vs_phase1_gate,
        "phase2_material_raw_gain_at_least_0_5_percent": phase2_material_raw_gain,
        "phase3x_vs_phase2": phase3x_vs_phase2,
        "phase2_is_better_global_parent": phase2_is_better_parent,
        "decision": (
            "use_phase2_as_new_global_parent"
            if phase2_is_better_parent
            else "retain_phase1_and_redesign_confidence_adapter_training"
        ),
        "provenance": {
            "original_baseline": baseline_provenance,
            "phase1": phase1_provenance,
            "phase2": phase2_provenance,
            "phase3x": phase3x_provenance,
            "scene_manifest": {
                "path": str(args.scene_manifest),
                "sha256": _sha256(args.scene_manifest),
            },
        },
        "candidate_selection": False,
        "official_test_set_used": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
