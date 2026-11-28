#!/usr/bin/env python3
"""Strip train decision labels/outcomes from online wrong-scene source metadata."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


SAFE_FIELDS = (
    "episode_identity_sha256",
    "scene_id",
    "split",
    "object_category",
    "decision_index",
    "candidate_count",
    "candidate_with_point_evidence_count",
    "local_token_count",
    "training_cache_path",
)
REQUIRED_INPUT_FIELDS = tuple(
    field for field in SAFE_FIELDS if field != "local_token_count"
)
FORBIDDEN_PREFIXES = (
    "decision_label",
    "target_candidate",
    "teacher_distance",
    "success",
    "spl_",
    "final_dtg",
    "reward",
    "goal_coordinate",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--task", choices=("objectnav", "vlnce"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(
        args.input.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        source = json.loads(line)
        missing = [field for field in REQUIRED_INPUT_FIELDS if field not in source]
        if missing:
            raise ValueError(f"input row {line_number} lacks {missing}")
        if str(source["split"]) != "train":
            raise ValueError(f"input row {line_number} is not train")
        if source.get("goal_coordinates_in_training_cache") is not False:
            raise ValueError(f"input row {line_number} lacks no-goal cache proof")
        cache = Path(source["training_cache_path"])
        if not cache.is_file():
            raise FileNotFoundError(cache)
        row = {field: source.get(field) for field in SAFE_FIELDS}
        # Older active ObjectNav collectors predate this diagnostic field.  It
        # affects only source ranking; the transplant still matches the target
        # point count exactly and therefore has no evidence-quantity confound.
        row["local_token_count"] = int(source.get("local_token_count") or 0)
        row.update(
            {
                "schema": "nav3r-online-wrong-scene-bank-row/v30",
                "task": args.task,
                "source_metadata_split": "official_train",
                "contains_teacher_decision": False,
                "contains_navigation_outcome": False,
                "contains_goal_coordinates": False,
            }
        )
        if any(
            key.lower().startswith(FORBIDDEN_PREFIXES)
            for key in row
            if key
            not in {
                "contains_teacher_decision",
                "contains_navigation_outcome",
                "contains_goal_coordinates",
            }
        ):
            raise RuntimeError("sanitized row unexpectedly contains a forbidden field")
        rows.append(row)
    if not rows:
        raise RuntimeError("empty wrong-scene bank")
    if len({str(row["scene_id"]) for row in rows}) < 3:
        raise RuntimeError("wrong-scene bank requires at least three train scenes")
    identities = {
        (str(row["episode_identity_sha256"]), int(row["decision_index"]))
        for row in rows
    }
    if len(identities) != len(rows):
        raise RuntimeError("duplicate episode-decision rows in wrong-scene bank")

    rows.sort(
        key=lambda row: (
            str(row["scene_id"]),
            str(row["episode_identity_sha256"]),
            int(row["decision_index"]),
        )
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    report = {
        "schema": "nav3r-online-wrong-scene-bank-report/v30",
        "status": "pass",
        "task": args.task,
        "row_count": len(rows),
        "episode_count": len({str(row["episode_identity_sha256"]) for row in rows}),
        "scene_count": len({str(row["scene_id"]) for row in rows}),
        "source_split": "official_train",
        "safe_matching_fields": list(SAFE_FIELDS[:-1]),
        "contains_teacher_decisions": False,
        "contains_navigation_outcomes": False,
        "contains_goal_coordinates": False,
        "input_sha256": sha256_file(args.input),
        "output_sha256": sha256_file(args.output),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
