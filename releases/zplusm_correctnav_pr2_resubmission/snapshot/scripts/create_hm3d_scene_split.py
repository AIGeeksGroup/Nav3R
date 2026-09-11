from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from nav3r.hm3d_split import (
    scene_manifest_sha256,
    select_length_stratified_validation,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a deterministic, length-stratified HM3D train/validation split."
    )
    parser.add_argument("--data-root", default="data/processed_hm3d")
    parser.add_argument("--output-dir", default="configs/data_splits")
    parser.add_argument("--name", default="hm3d_nav3r_v1")
    parser.add_argument("--val-count", type=int, default=6)
    parser.add_argument("--seed", default="nav3r-hm3d-validation-v1")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scene_root = Path(args.data_root) / "scans_train"
    if not scene_root.is_dir():
        raise FileNotFoundError(f"HM3D training directory not found: {scene_root}")

    frame_counts = {}
    for scene_dir in sorted(scene_root.glob("hm3d-*")):
        if not scene_dir.is_dir():
            continue
        count = len(list((scene_dir / "color").glob("*.jpg")))
        if count >= 2:
            frame_counts[scene_dir.name] = count

    training, validation = select_length_stratified_validation(
        frame_counts,
        val_count=args.val_count,
        seed=args.seed,
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / f"{args.name}_train.txt"
    val_path = output_dir / f"{args.name}_val.txt"
    metadata_path = output_dir / f"{args.name}.json"

    train_path.write_text("".join(f"{name}\n" for name in training), encoding="utf-8")
    val_path.write_text("".join(f"{name}\n" for name in validation), encoding="utf-8")
    metadata = {
        "name": args.name,
        "method": "length_stratified_sha256_v1",
        "seed": args.seed,
        "source_split": "scans_train",
        "total_scenes": len(frame_counts),
        "train_scenes": len(training),
        "validation_scenes": len(validation),
        "train_manifest_sha256": scene_manifest_sha256(training),
        "validation_manifest_sha256": scene_manifest_sha256(validation),
        "frame_counts": {name: frame_counts[name] for name in sorted(frame_counts)},
        "validation_scene_names": validation,
    }
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
