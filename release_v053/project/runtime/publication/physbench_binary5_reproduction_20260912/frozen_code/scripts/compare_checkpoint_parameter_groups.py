from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from safetensors import safe_open


OPERATIONAL_BUFFERS = {"epoch_fraction", "train_total_samples", "train_total_images"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _group(key: str) -> str:
    if "aggregator.hint_" in key:
        return "hint_adapter"
    if "camera_head." in key:
        return "camera_head"
    if "depth_head." in key:
        return "depth_head"
    if "point_head." in key:
        return "point_head"
    return "backbone_other"


def compare(parent_path: Path, child_path: Path) -> dict:
    groups: dict[str, dict[str, float | int]] = {}
    changed_operational: dict[str, dict[str, float]] = {}
    with safe_open(str(parent_path), framework="pt", device="cpu") as parent, safe_open(
        str(child_path), framework="pt", device="cpu"
    ) as child:
        parent_keys, child_keys = set(parent.keys()), set(child.keys())
        for key in sorted(parent_keys & child_keys):
            before = parent.get_tensor(key).float()
            after = child.get_tensor(key).float()
            delta = after - before
            delta_squared = float((delta * delta).sum())
            if key in OPERATIONAL_BUFFERS:
                if delta_squared:
                    changed_operational[key] = {
                        "before": float(before),
                        "after": float(after),
                    }
                continue
            name = _group(key)
            record = groups.setdefault(
                name,
                {
                    "key_count": 0,
                    "parent_squared_l2": 0.0,
                    "delta_squared_l2": 0.0,
                    "max_absolute_delta": 0.0,
                    "changed_key_count": 0,
                },
            )
            record["key_count"] += 1
            record["parent_squared_l2"] += float((before * before).sum())
            record["delta_squared_l2"] += delta_squared
            record["max_absolute_delta"] = max(
                float(record["max_absolute_delta"]), float(delta.abs().max())
            )
            if delta_squared:
                record["changed_key_count"] += 1
        extra_child = sorted(child_keys - parent_keys)
        extra_parent = sorted(parent_keys - child_keys)

    for record in groups.values():
        parent_l2 = math.sqrt(float(record.pop("parent_squared_l2")))
        delta_l2 = math.sqrt(float(record.pop("delta_squared_l2")))
        record["delta_l2"] = delta_l2
        record["relative_l2"] = delta_l2 / max(parent_l2, 1e-12)
    return {
        "parent": {"path": str(parent_path), "sha256": _sha256(parent_path)},
        "child": {"path": str(child_path), "sha256": _sha256(child_path)},
        "groups": groups,
        "extra_child_keys": extra_child,
        "extra_parent_keys": extra_parent,
        "changed_operational_buffers": changed_operational,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--child", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = compare(args.parent, args.child)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
