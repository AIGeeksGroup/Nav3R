#!/usr/bin/env python3
"""Freeze a quality-screened, label-performance-blind OVON validation panel."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.train_ptv3_mtu3d_real_ovon_l40s import (
    load_feature_memory,
    load_ovon_decisions,
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select_validation_panel(
    candidates: list[dict[str, Any]],
    *,
    panel_size: int,
    required_scene_ids: list[str],
) -> list[dict[str, Any]]:
    passed = {
        row["scene_id"]: row
        for row in candidates
        if row.get("status") == "passed"
    }
    missing = sorted(set(required_scene_ids) - set(passed))
    if missing:
        raise RuntimeError(f"Required validation scenes failed screening: {missing}")
    if panel_size < len(required_scene_ids):
        raise ValueError("Panel size is smaller than the required scene list")
    ranked = sorted(
        passed.values(),
        key=lambda row: (-int(row["valid_ovon_decisions"]), row["scene_id"]),
    )
    selected = [passed[scene_id] for scene_id in required_scene_ids]
    selected_ids = set(required_scene_ids)
    selected.extend(
        row
        for row in ranked
        if row["scene_id"] not in selected_ids
    )
    selected = selected[:panel_size]
    if len(selected) != panel_size:
        raise RuntimeError(
            f"Only {len(selected)} screened scenes are available for a "
            f"{panel_size}-scene panel"
        )
    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--candidate-manifest",
        type=Path,
        default=Path("runtime/ptv3/alignment_manifest_17train_validation_candidates.json"),
    )
    parser.add_argument(
        "--screen-result",
        type=Path,
        default=Path("runtime/ptv3/status/validation_scene_screen.json"),
    )
    parser.add_argument(
        "--feature-root",
        type=Path,
        default=Path("runtime/ptv3/data/extracted/embodied_scan_stage2_feat/HM3D"),
    )
    parser.add_argument(
        "--vle-root",
        type=Path,
        default=Path("runtime/ptv3/data/extracted/embodied_scan_vle_data/ovon"),
    )
    parser.add_argument("--panel-size", type=int, default=5)
    parser.add_argument("--required-frame-selection", default="geometry_path")
    parser.add_argument(
        "--required-scene-id", action="append", default=["wcojb4TFT35"]
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("runtime/ptv3/alignment_manifest_17train_5val_final.json"),
    )
    args = parser.parse_args()

    manifest = json.loads(args.candidate_manifest.read_text(encoding="utf-8"))
    screen = json.loads(args.screen_result.read_text(encoding="utf-8"))
    if not manifest.get("leakage_check_passed"):
        raise RuntimeError("Candidate manifest failed the leakage check")
    if screen.get("status") != "complete":
        raise RuntimeError("Validation quality screen is incomplete")
    if screen.get("frame_selection") != args.required_frame_selection:
        raise RuntimeError(
            "Validation screen used the wrong frame-selection policy: "
            f"{screen.get('frame_selection')} != {args.required_frame_selection}"
        )
    if screen.get("alignment_manifest_sha256") != sha256_file(
        args.candidate_manifest
    ):
        raise RuntimeError("Screen result does not match the candidate manifest")

    authorized = set(manifest["validation_scene_ids"])
    rows = []
    for row in screen["scenes"]:
        scene_id = row["scene_id"]
        if scene_id not in authorized:
            raise RuntimeError(f"Screened unauthorized scene: {scene_id}")
        enriched = dict(row)
        if row.get("status") == "passed":
            matches = sorted(args.feature_root.glob(f"*-{scene_id}_*.pth"))
            if not matches:
                raise FileNotFoundError(f"No Stage-2 feature file for {scene_id}")
            official_id = matches[0].name.split("_")[0]
            memory = load_feature_memory(args.feature_root.glob(f"{official_id}_*.pth"))
            annotation = args.vle_root / "val_seen" / f"{official_id}.json"
            decisions = load_ovon_decisions(
                annotation, visible_feature_ids=set(memory), limit=0
            )
            enriched["official_scene_id"] = official_id
            enriched["valid_ovon_decisions"] = len(decisions)
        rows.append(enriched)

    selected = select_validation_panel(
        rows,
        panel_size=args.panel_size,
        required_scene_ids=args.required_scene_id,
    )
    train_ids = list(manifest["selected_train_scene_ids"])
    validation_ids = [row["scene_id"] for row in selected]
    if set(train_ids) & set(validation_ids):
        raise RuntimeError("Training/validation scene leakage after selection")

    final = dict(manifest)
    final["schema"] = "nav3r-ptv3-mtu3d-alignment/v2"
    final["validation_scene_ids"] = validation_ids
    final["validation_selection"] = {
        "policy": (
            "require_prespecified_anchor_then_rank_quality-passed_val_seen_"
            "scenes_by_valid_decision_count_desc_then_scene_id"
        ),
        "uses_navigation_accuracy_or_loss": False,
        "required_scene_ids": args.required_scene_id,
        "candidate_manifest": str(args.candidate_manifest),
        "candidate_manifest_sha256": sha256_file(args.candidate_manifest),
        "screen_result": str(args.screen_result),
        "screen_result_sha256": sha256_file(args.screen_result),
        "selected_scene_details": selected,
    }
    final["notes"] = [
        *manifest.get("notes", []),
        "Validation selection used geometry gates and available decision count only; no navigation metric was inspected.",
        "This panel supports offline OVON metrics only and never authorizes SR/SPL claims.",
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(final, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(final, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
