#!/usr/bin/env python3
"""Validate the frozen E4 7Scenes/NRGBD inventory before model evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root-7scenes", type=Path, required=True)
    parser.add_argument("--root-nrgbd", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if manifest.get("name") != "nav3r_external_blind_v1":
        raise SystemExit("unexpected external manifest name")
    failures: list[str] = []
    records: list[dict[str, object]] = []

    seven = manifest["datasets"]["7scenes"]
    for sequence, expected in seven["sequences"].items():
        scene, sequence_name = sequence.split("/", 1)
        sequence_root = args.root_7scenes / scene / sequence_name
        color_files = sorted(sequence_root.glob("frame-*.color.png"))
        frame_count = len(color_files)
        selected = list(range(0, frame_count, 200))
        required = []
        for index in expected["selected_indices"]:
            prefix = sequence_root / f"frame-{int(index):06d}"
            required.extend(
                [
                    Path(f"{prefix}.color.png"),
                    Path(f"{prefix}.depth.proj.png"),
                    Path(f"{prefix}.pose.txt"),
                ]
            )
        missing = [str(path) for path in required if not path.is_file()]
        split_file = args.root_7scenes / scene / "TestSplit.txt"
        if frame_count != int(expected["frame_count"]):
            failures.append(
                f"7scenes/{sequence}: frame_count={frame_count} "
                f"expected={expected['frame_count']}"
            )
        if selected != list(expected["selected_indices"]):
            failures.append(f"7scenes/{sequence}: selected indices differ")
        if missing:
            failures.append(f"7scenes/{sequence}: missing {len(missing)} selected files")
        if not split_file.is_file():
            failures.append(f"7scenes/{scene}: TestSplit.txt missing")
        records.append(
            {
                "dataset": "7scenes",
                "sequence": sequence,
                "frame_count": frame_count,
                "selected_indices": selected,
                "selected_required_file_count": len(required),
                "selected_missing_file_count": len(missing),
            }
        )

    nrgbd = manifest["datasets"]["NRGBD"]
    for sequence, expected in nrgbd["sequences"].items():
        sequence_root = args.root_nrgbd / sequence
        image_root = sequence_root / "images"
        image_files = sorted(path for path in image_root.iterdir() if path.is_file()) if image_root.is_dir() else []
        frame_count = len(image_files)
        step = max(1, min(500, frame_count // 2)) if frame_count else 1
        selected = list(range(0, frame_count, step))
        required = []
        for index in expected["selected_indices"]:
            required.extend(
                [
                    image_root / f"img{int(index)}.png",
                    sequence_root / "depth" / f"depth{int(index)}.png",
                ]
            )
        poses = sequence_root / "poses.txt"
        missing = [str(path) for path in required if not path.is_file()]
        pose_lines = len(poses.read_text(encoding="utf-8").splitlines()) if poses.is_file() else 0
        required_pose_lines = 4 * (max(expected["selected_indices"]) + 1)
        if frame_count != int(expected["frame_count"]):
            failures.append(
                f"NRGBD/{sequence}: frame_count={frame_count} "
                f"expected={expected['frame_count']}"
            )
        if selected != list(expected["selected_indices"]):
            failures.append(f"NRGBD/{sequence}: selected indices differ")
        if missing:
            failures.append(f"NRGBD/{sequence}: missing {len(missing)} selected files")
        if pose_lines < required_pose_lines:
            failures.append(
                f"NRGBD/{sequence}: pose_lines={pose_lines} required={required_pose_lines}"
            )
        records.append(
            {
                "dataset": "NRGBD",
                "sequence": sequence,
                "frame_count": frame_count,
                "selected_indices": selected,
                "selected_required_file_count": len(required),
                "selected_missing_file_count": len(missing),
                "pose_lines": pose_lines,
            }
        )

    output = {
        "schema": "nav3r-icra2027-v011-e4-external-inventory-audit/v1",
        "status": "passed" if not failures else "failed",
        "manifest": str(args.manifest),
        "manifest_sha256": sha256(args.manifest),
        "expected_sequence_count": 27,
        "observed_sequence_count": len(records),
        "failures": failures,
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: output[key] for key in ("status", "observed_sequence_count", "failures")}))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
