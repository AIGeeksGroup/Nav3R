#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def internal_sha(rows: list[dict[str, Any]]) -> str:
    payload = json.dumps(
        rows, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-selection", type=Path, required=True)
    parser.add_argument("--prior-selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    full = json.loads(args.full_selection.read_text(encoding="utf-8"))
    prior = json.loads(args.prior_selection.read_text(encoding="utf-8"))
    if not (
        full.get("schema") == "nav3r-hm3d-objectnav-selection/v7-all-valid-heldout"
        and int(full.get("episode_count", -1)) == 386
        and int(full.get("unique_scene_count", -1)) == 14
        and prior.get("schema")
        == "nav3r-hm3d-objectnav-selection/v187-identity-fresh66"
        and int(prior.get("episode_count", -1)) == 66
    ):
        raise RuntimeError("source selection contract mismatch")

    full_rows = list(full["episodes"])
    prior_ids = {str(row["identity_sha256"]) for row in prior["episodes"]}
    full_ids = [str(row["identity_sha256"]) for row in full_rows]
    if len(full_ids) != len(set(full_ids)):
        raise RuntimeError("full selection has duplicate identities")
    if not prior_ids.issubset(set(full_ids)):
        raise RuntimeError("v187 identities are not a subset of the full panel")
    rows = [row for row in full_rows if str(row["identity_sha256"]) not in prior_ids]
    if len(rows) != 320:
        raise RuntimeError(f"expected 320 fresh identities, found {len(rows)}")

    metric_tokens = ("success_", "spl_", "soft_spl", "final_dtg", "collision")
    for row in rows:
        leaked = [key for key in row if any(token in key.lower() for token in metric_tokens)]
        if leaked:
            raise RuntimeError(f"selection copied navigation outcomes: {leaked}")

    scene_counts = Counter(str(row["scene_id"]) for row in rows)
    category_counts = Counter(str(row["object_category"]) for row in rows)
    output = {
        "schema": "nav3r-hm3d-objectnav-selection/v191-fresh320-of-full386",
        "dataset": "official HM3D ObjectNav-v2",
        "split": "val",
        "selection_mode": "all_full386_identities_minus_frozen_v187_identity66",
        "episode_count": len(rows),
        "unique_scene_count": len(scene_counts),
        "scene_episode_counts": dict(sorted(scene_counts.items())),
        "category_counts": dict(sorted(category_counts.items())),
        "source_full_episode_count": len(full_rows),
        "excluded_prior_episode_count": len(prior_ids),
        "prior_identity_overlap_count": 0,
        "full_union_count": len(rows) + len(prior_ids),
        "navigation_metrics_read_or_used": False,
        "navigation_metric_fields_copied_to_output": False,
        "source_full_selection_sha256": sha256_file(args.full_selection),
        "source_prior_selection_sha256": sha256_file(args.prior_selection),
        "selection_sha256": internal_sha(rows),
        "episodes": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "episode_count": len(rows),
                "scene_count": len(scene_counts),
                "selection_sha256": output["selection_sha256"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
