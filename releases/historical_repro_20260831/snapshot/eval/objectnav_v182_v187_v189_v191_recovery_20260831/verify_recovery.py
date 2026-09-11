#!/usr/bin/env python3
"""Static acceptance test for the incremental 2026-08-31 recovery package."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CONFIRMATION = ROOT / "REPRODUCTION_CONFIRMATION_20260831.json"

ACCEPTED_ONLINE_RUNS = (
    "v187_split_render_worker_gpu_full_r9_20260831",
    "v187_baseline_split_render_worker_r12_20260831",
    "v189_coordinate_historical_worker_gpu6_r13_20260831",
    "v189_ptv3_zero_short_historical_gpu5_r18_20260831",
    "v191_correct_historical_worker_gpu7_r14_20260831",
    "v191_baseline_historical_worker_gpu7_r15_20260831",
    "v191_raw_rgbd_historical_worker_gpu7_r17_20260831",
)

FORBIDDEN_LOCAL_SUFFIXES = {".pt", ".pth", ".ckpt", ".mp4", ".jsonl"}


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def find_one(root: Path, name: str) -> Path:
    matches = list(root.rglob(name))
    if len(matches) != 1:
        raise AssertionError(f"expected one {name} under {root}, found {len(matches)}")
    return matches[0]


def main() -> None:
    confirmation = load_json(CONFIRMATION)
    assert confirmation["verdict"] == (
        "all_four_versions_confirmed_reproducible_with_disclosed_boundaries"
    )
    assert confirmation["confirmed_versions"] == ["v182", "v187", "v189", "v191"]

    for relative, expected in confirmation["correction_package_files_sha256"].items():
        target = ROOT / relative
        assert target.is_file(), target
        assert sha256(target) == expected, target

    evidence = ROOT / "evidence"
    v182 = evidence / "v182_offline_gate_smoke_r1_20260831"
    v182_result = load_json(v182 / "smoke_result.json")
    assert v182_result["passed"] is True
    assert v182_result["optimizer_steps"] == 2
    assert v182_result["formal_hm3d_validation_touched"] is False
    assert all(v182_result["required_audits"].values())

    for run in ACCEPTED_ONLINE_RUNS:
        run_root = evidence / run
        exactness = load_json(run_root / "historical_exactness_audit.json")
        smoke = load_json(find_one(run_root, "smoke_result.json"))
        assert smoke["passed"] is True, run
        assert exactness["passed"] is True, run
        assert all(exactness["gates"].values()), run

    nonaccepted = evidence / "v189_ptv3_zero_historical_worker_gpu6_r16_20260831"
    assert load_json(find_one(nonaccepted, "smoke_result.json"))["passed"] is True
    assert load_json(nonaccepted / "historical_exactness_audit.json")["passed"] is False

    for path in ROOT.rglob("*.json"):
        load_json(path)
    for path in ROOT.rglob("*.py"):
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    forbidden = [path for path in ROOT.rglob("*") if path.suffix in FORBIDDEN_LOCAL_SUFFIXES]
    assert not forbidden, forbidden

    print(
        json.dumps(
            {
                "passed": True,
                "confirmed_versions": confirmation["confirmed_versions"],
                "accepted_online_reproductions": len(ACCEPTED_ONLINE_RUNS),
                "preserved_nonaccepted_reproductions": 1,
                "json_files_validated": len(list(ROOT.rglob("*.json"))),
                "python_files_parsed": len(list(ROOT.rglob("*.py"))),
                "large_assets_present_locally": False,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
