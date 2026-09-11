#!/usr/bin/env python3
"""Prove the frozen nDTW implementation agrees with FastDTW 0.3.4.

The formal evaluator uses a source-frozen compatibility implementation so the
metric cannot drift with the Python environment.  This audit compares it to an
isolated, SHA-pinned installation of the same FastDTW release before evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from nav3r.navigation.r2r_closed_loop import (
    VLNCE_FASTDTW_RADIUS,
    VLNCE_FASTDTW_SOURCE_ARCHIVE_SHA256,
    VLNCE_FASTDTW_VERSION,
    VLNCE_NDTW_BACKEND,
    fastdtw_0_3_4_radius1_euclidean,
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def static_tree_record(root: Path) -> dict[str, Any]:
    files = sorted(
        path for path in root.rglob("*")
        if path.is_file()
        and "__pycache__" not in path.parts
        and path.suffix != ".pyc"
    )
    if not files:
        raise RuntimeError(f"FastDTW installation is empty: {root}")
    digest = hashlib.sha256()
    records = []
    for path in files:
        relative = path.relative_to(root).as_posix()
        sha = file_sha256(path)
        size = path.stat().st_size
        digest.update(relative.encode("utf-8"))
        digest.update(bytes.fromhex(sha))
        records.append({"path": relative, "bytes": size, "sha256": sha})
    return {
        "root": str(root.resolve()),
        "file_count": len(records),
        "tree_sha256": digest.hexdigest(),
        "files": records,
    }


def euclidean(left: Any, right: Any) -> float:
    return float(
        np.linalg.norm(
            np.asarray(left, dtype=np.float64)
            - np.asarray(right, dtype=np.float64),
            ord=2,
        )
    )


def build_cases() -> list[tuple[np.ndarray, np.ndarray]]:
    cases = [
        (np.zeros((1, 3)), np.zeros((1, 3))),
        (np.zeros((1, 3)), np.ones((5, 3))),
        (np.arange(15, dtype=np.float64).reshape(5, 3), np.zeros((1, 3))),
        (
            np.asarray([[0, 0, 0], [1, 0, 0]], dtype=np.float64),
            np.asarray([[0, 0, 0], [2, 0, 0]], dtype=np.float64),
        ),
    ]
    rng = np.random.default_rng(20260813)
    for index in range(96):
        len_x = 1 + index % 41
        len_y = 1 + (index * 17) % 47
        x = np.cumsum(rng.normal(size=(len_x, 3)), axis=0)
        y = np.cumsum(rng.normal(size=(len_y, 3)), axis=0)
        cases.append((x, y))
    return cases


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--package-root", type=Path, required=True)
    parser.add_argument("--source-archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    package_root = args.package_root.resolve()
    source_archive = args.source_archive.resolve()
    if not source_archive.is_file():
        raise FileNotFoundError(source_archive)
    source_sha = file_sha256(source_archive)
    if source_sha != VLNCE_FASTDTW_SOURCE_ARCHIVE_SHA256:
        raise RuntimeError(
            f"FastDTW source SHA mismatch: {source_sha} != "
            f"{VLNCE_FASTDTW_SOURCE_ARCHIVE_SHA256}"
        )
    distributions = list(importlib.metadata.distributions(path=[str(package_root)]))
    matching = [
        item for item in distributions
        if str(item.metadata.get("Name", "")).lower() == "fastdtw"
    ]
    if len(matching) != 1 or matching[0].version != VLNCE_FASTDTW_VERSION:
        raise RuntimeError(
            "isolated FastDTW distribution is missing or has the wrong version"
        )
    sys.path.insert(0, str(package_root))
    from fastdtw import fastdtw as reference_fastdtw  # type: ignore

    drifts: list[float] = []
    rows: list[dict[str, Any]] = []
    for index, (trajectory, reference) in enumerate(build_cases()):
        expected, _ = reference_fastdtw(
            trajectory,
            reference,
            radius=VLNCE_FASTDTW_RADIUS,
            dist=euclidean,
        )
        observed = fastdtw_0_3_4_radius1_euclidean(trajectory, reference)
        drift = abs(float(expected) - float(observed))
        drifts.append(drift)
        rows.append(
            {
                "case": index,
                "trajectory_positions": len(trajectory),
                "reference_positions": len(reference),
                "reference_distance": float(expected),
                "compat_distance": float(observed),
                "absolute_drift": drift,
            }
        )
    maximum_drift = max(drifts, default=math.inf)
    if maximum_drift > 1.0e-12:
        raise RuntimeError(f"FastDTW compatibility drifted by {maximum_drift}")

    payload = {
        "schema": "nav3r-correctnav-fis-fastdtw-compat-audit/v1",
        "status": "complete",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "backend": VLNCE_NDTW_BACKEND,
        "fastdtw_version": VLNCE_FASTDTW_VERSION,
        "fastdtw_radius": VLNCE_FASTDTW_RADIUS,
        "distance": "euclidean_l2_float64",
        "source_archive": str(source_archive),
        "source_archive_sha256": source_sha,
        "isolated_installation": static_tree_record(package_root),
        "comparison_case_count": len(rows),
        "maximum_absolute_drift": maximum_drift,
        "tolerance": 1.0e-12,
        "comparisons": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, args.output)


if __name__ == "__main__":
    main()
