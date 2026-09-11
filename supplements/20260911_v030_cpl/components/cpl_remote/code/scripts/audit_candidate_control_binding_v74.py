#!/usr/bin/env python3
"""Audit that coordinate/semantic controls truly break candidate binding.

This is a data-chain audit, not a model metric.  It checks modality isolation,
per-candidate evidence counts, and the fraction of valid points/candidates
whose coordinate shell or lifted semantic feature actually changes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Mapping

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_online_candidate_local_ptv3_mtu3d_v26 import (
    CONTROL_SEED,
    shuffle_coordinates,
    shuffle_semantics,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _tensor_equal(left: Mapping[str, Any], right: Mapping[str, Any], key: str) -> bool:
    return torch.equal(torch.as_tensor(left[key]), torch.as_tensor(right[key]))


def audit_local_memory(local: Mapping[str, Any], *, seed: int) -> dict[str, Any]:
    coordinate = shuffle_coordinates(local, seed=seed)
    semantic = shuffle_semantics(local, seed=seed)
    point_mask = torch.as_tensor(local["local_point_mask"]).bool()
    semantic_mask = point_mask & torch.as_tensor(local["local_semantic_mask"]).bool()
    point_candidates = point_mask.any(dim=-1)
    semantic_candidates = semantic_mask.any(dim=-1)

    old_locs = torch.as_tensor(local["local_point_locs"]).float()
    new_locs = torch.as_tensor(coordinate["local_point_locs"]).float()
    coordinate_changed = torch.linalg.vector_norm(new_locs - old_locs, dim=-1) > 1.0e-6
    old_shell = torch.as_tensor(local["local_shell_index"]).long()
    new_shell = torch.as_tensor(coordinate["local_shell_index"]).long()
    shell_changed = (old_shell != new_shell) & point_mask

    old_semantic = torch.as_tensor(local["local_semantic_features"]).float()
    new_semantic = torch.as_tensor(semantic["local_semantic_features"]).float()
    semantic_changed = (
        torch.linalg.vector_norm(new_semantic - old_semantic, dim=-1) > 1.0e-6
    ) & semantic_mask

    return {
        "point_count": int(point_mask.sum()),
        "semantic_point_count": int(semantic_mask.sum()),
        "point_candidate_count": int(point_candidates.sum()),
        "semantic_candidate_count": int(semantic_candidates.sum()),
        "coordinate_changed_point_count": int((coordinate_changed & point_mask).sum()),
        "shell_changed_point_count": int(shell_changed.sum()),
        "coordinate_changed_candidate_count": int(
            (coordinate_changed & point_mask).any(dim=-1).sum()
        ),
        "shell_changed_candidate_count": int(shell_changed.any(dim=-1).sum()),
        "semantic_changed_point_count": int(semantic_changed.sum()),
        "semantic_changed_candidate_count": int(semantic_changed.any(dim=-1).sum()),
        "coordinate_control_invariants": {
            "point_mask_exact": _tensor_equal(local, coordinate, "local_point_mask"),
            "ptv3_features_exact": _tensor_equal(
                local, coordinate, "local_backbone_features"
            ),
            "semantic_features_exact": _tensor_equal(
                local, coordinate, "local_semantic_features"
            ),
            "query_locs_exact": _tensor_equal(local, coordinate, "query_locs"),
        },
        "semantic_control_invariants": {
            "point_mask_exact": _tensor_equal(local, semantic, "local_point_mask"),
            "semantic_mask_exact": _tensor_equal(
                local, semantic, "local_semantic_mask"
            ),
            "ptv3_features_exact": _tensor_equal(
                local, semantic, "local_backbone_features"
            ),
            "point_locs_exact": _tensor_equal(local, semantic, "local_point_locs"),
            "query_locs_exact": _tensor_equal(local, semantic, "query_locs"),
        },
    }


def _rate(numerator: int, denominator: int) -> float:
    return float(numerator / denominator) if denominator else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--maximum-records", type=int, default=600)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.maximum_records < 1:
        raise ValueError("maximum-records must be positive")

    labels_path = args.labels.resolve()
    rows = [
        json.loads(line)
        for line in labels_path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    rows.sort(
        key=lambda row: (
            str(row["scene_id"]),
            str(row["episode_identity_sha256"]),
            int(row["decision_index"]),
        )
    )
    if len(rows) > args.maximum_records:
        indices = np.linspace(0, len(rows) - 1, args.maximum_records, dtype=int)
        rows = [rows[int(index)] for index in indices]

    audits = []
    for index, row in enumerate(rows):
        payload = torch.load(
            row["training_cache_path"], map_location="cpu", weights_only=False
        )
        audits.append(
            audit_local_memory(payload["local_memory"], seed=CONTROL_SEED + index)
        )

    totals = {
        key: int(sum(audit[key] for audit in audits))
        for key in (
            "point_count",
            "semantic_point_count",
            "point_candidate_count",
            "semantic_candidate_count",
            "coordinate_changed_point_count",
            "shell_changed_point_count",
            "coordinate_changed_candidate_count",
            "shell_changed_candidate_count",
            "semantic_changed_point_count",
            "semantic_changed_candidate_count",
        )
    }
    invariant_groups = (
        "coordinate_control_invariants",
        "semantic_control_invariants",
    )
    invariants = {
        group: {
            key: all(bool(audit[group][key]) for audit in audits)
            for key in audits[0][group]
        }
        for group in invariant_groups
    }
    rates = {
        "coordinate_changed_valid_point_fraction": _rate(
            totals["coordinate_changed_point_count"], totals["point_count"]
        ),
        "shell_changed_valid_point_fraction": _rate(
            totals["shell_changed_point_count"], totals["point_count"]
        ),
        "coordinate_changed_evidence_candidate_fraction": _rate(
            totals["coordinate_changed_candidate_count"],
            totals["point_candidate_count"],
        ),
        "shell_changed_evidence_candidate_fraction": _rate(
            totals["shell_changed_candidate_count"], totals["point_candidate_count"]
        ),
        "semantic_changed_valid_point_fraction": _rate(
            totals["semantic_changed_point_count"], totals["semantic_point_count"]
        ),
        "semantic_changed_evidence_candidate_fraction": _rate(
            totals["semantic_changed_candidate_count"],
            totals["semantic_candidate_count"],
        ),
    }
    gates = {
        "all_declared_invariants_exact": all(
            value for group in invariants.values() for value in group.values()
        ),
        "coordinates_changed_on_at_least_95pct_evidence_candidates": (
            rates["coordinate_changed_evidence_candidate_fraction"] >= 0.95
        ),
        "shell_binding_changed_on_at_least_50pct_evidence_candidates": (
            rates["shell_changed_evidence_candidate_fraction"] >= 0.50
        ),
        "semantics_changed_on_at_least_95pct_evidence_candidates": (
            rates["semantic_changed_evidence_candidate_fraction"] >= 0.95
        ),
    }
    gates["passed"] = all(gates.values())
    report = {
        "schema": "nav3r-candidate-control-binding-audit/v74",
        "status": "pass" if gates["passed"] else "fail",
        "role": "control-strength/data-chain audit; not a navigation metric",
        "labels_sha256": sha256_file(labels_path),
        "record_count": len(audits),
        "totals": totals,
        "rates": rates,
        "invariants": invariants,
        "gates": gates,
    }
    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": report["status"], "output": str(output_path)}))


if __name__ == "__main__":
    main()
