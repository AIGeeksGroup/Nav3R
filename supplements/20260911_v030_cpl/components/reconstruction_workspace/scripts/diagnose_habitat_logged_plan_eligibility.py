#!/usr/bin/env python3
"""Audit logged-decision eligibility without loading navigation models."""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def normalize(value: str) -> str:
    return " ".join(value.lower().replace("_", " ").split())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    args = parser.parse_args()
    project = args.project_root.resolve()
    runtime = project / "runtime/ptv3"
    sys.path.insert(0, str(project))
    from scripts.train_ptv3_mtu3d_real_ovon_l40s import (
        balanced_limit_decisions,
        decision_identity,
        disjoint_balanced_decision_splits,
        load_feature_memory,
        load_ovon_decisions,
    )

    manifest = json.loads(
        (runtime / "alignment_manifest_17train_5val_final.json").read_text()
    )
    feature_root = runtime / "data/extracted/embodied_scan_stage2_feat/HM3D"
    vle_root = runtime / "data/extracted/embodied_scan_vle_data/ovon/val_seen"
    objectnav_root = (
        project / "runtime/habitat/data/datasets/objectnav_hm3d_v2/val/content"
    )
    output = {}
    for scene_id in manifest["validation_scene_ids"]:
        feature_files = sorted(feature_root.glob(f"*-{scene_id}_*.pth"))
        official_id = feature_files[0].name.split("_")[0]
        memory = load_feature_memory(feature_files)
        samples = load_ovon_decisions(
            vle_root / f"{official_id}.json",
            visible_feature_ids=set(memory),
            limit=0,
        )
        reserved = set()
        split_counts = []
        for offset in (0, 64, 128, 192):
            if offset == 0:
                selected = balanced_limit_decisions(samples, 64)
            else:
                selected = disjoint_balanced_decision_splits(samples, (offset, 64))[1]
            split_counts.append(len(selected))
            reserved.update(decision_identity(sample) for sample in selected)
        unreserved = [sample for sample in samples if decision_identity(sample) not in reserved]
        unreserved_object = [sample for sample in unreserved if sample["is_object_decision"]]
        with gzip.open(objectnav_root / f"{scene_id}.json.gz", "rt") as stream:
            episodes = json.load(stream)["episodes"]
        episode_map = {}
        for index, episode in enumerate(episodes):
            episode_map[str(index)] = episode
            episode_map[str(episode.get("episode_id", index))] = episode
        mapped = [sample for sample in unreserved_object if sample["episode_id"] in episode_map]
        category_matched = [
            sample
            for sample in mapped
            if normalize(sample["sentence"])
            == normalize(str(episode_map[sample["episode_id"]].get("object_category", "")))
        ]
        output[scene_id] = {
            "official_id": official_id,
            "filtered_decisions": len(samples),
            "filtered_object": sum(bool(sample["is_object_decision"]) for sample in samples),
            "filtered_frontier": sum(not bool(sample["is_object_decision"]) for sample in samples),
            "reserved_unique": len(reserved),
            "split_counts": split_counts,
            "unreserved": len(unreserved),
            "unreserved_object": len(unreserved_object),
            "unreserved_episode_count": len({sample["episode_id"] for sample in unreserved}),
            "mapped_object": len(mapped),
            "category_matched_object": len(category_matched),
            "unreserved_sentences": dict(Counter(sample["sentence"] for sample in unreserved_object)),
            "objectnav_categories": dict(Counter(str(ep.get("object_category", "")) for ep in episodes)),
        }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
