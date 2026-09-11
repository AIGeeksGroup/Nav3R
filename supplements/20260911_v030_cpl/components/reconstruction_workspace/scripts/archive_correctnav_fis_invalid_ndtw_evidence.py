#!/usr/bin/env python3
"""Recoverably archive val_seen evidence produced without VLN-CE nDTW.

This one-shot maintenance action refuses to run while the experiment service is
active, proves the old outputs have the known missing-metric signature, moves
only the two named trials and their per-shard status files, and retains hashes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def within(path: Path, root: Path) -> Path:
    resolved = path.resolve()
    resolved.relative_to(root.resolve())
    return resolved


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError(f"expected JSON object: {path}")
    return payload


def service_is_inactive() -> dict[str, str]:
    result = subprocess.run(
        [
            "systemctl", "--user", "show",
            "nav3r-correctnav-fis-experiment.service",
            "-p", "ActiveState", "-p", "SubState", "-p", "MainPID",
            "--no-pager",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    state = {}
    for line in result.stdout.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            state[key] = value
    if state != {"MainPID": "0", "ActiveState": "inactive", "SubState": "dead"}:
        raise RuntimeError(f"experiment service is not inactive: {state}")
    return state


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--archive-name", required=True)
    args = parser.parse_args()

    root = args.project_root.resolve()
    status_root = within(root / "runtime/correctnav/status/formal_20260811", root)
    eval_root = within(root / "runtime/correctnav/fis_evaluation", root)
    archive = within(status_root / "invalid_evidence" / args.archive_name, root)
    if archive.exists():
        raise FileExistsError(f"archive target already exists: {archive}")
    service = service_is_inactive()

    official = eval_root / "val_seen_rgb_official4_seed42"
    g0 = eval_root / "val_seen_G0_seed42"
    for path in (official, g0):
        if not path.is_dir():
            raise FileNotFoundError(path)
    official_summary = load_json(official / "group_summary.json")
    metrics = official_summary.get("metrics", official_summary)
    if float(metrics.get("ndtw", -1.0)) != 0.0 or float(metrics.get("sdtw", -1.0)) != 0.0:
        raise RuntimeError("official4 does not have the expected zero nDTW/SDTW signature")
    g0_jsonl = sorted((g0 / "jsonl").glob("shard*of6.jsonl"))
    if not g0_jsonl:
        raise RuntimeError("partial G0 JSONL evidence is missing")
    first_record = None
    for source in g0_jsonl:
        for line in source.read_text(encoding="utf-8").splitlines():
            candidate = json.loads(line)
            if candidate.get("status") == "complete":
                first_record = candidate
                break
        if first_record is not None:
            break
    if (
        not isinstance(first_record, dict)
        or float(first_record.get("ndtw", -1.0)) != 0.0
        or float(first_record.get("sdtw", -1.0)) != 0.0
        or "dtw_audit" in first_record
    ):
        raise RuntimeError("G0 does not have the expected missing-DTW-audit signature")

    status_files = []
    status_dir = status_root / "val_seen_evaluation"
    for prefix in ("val_seen_rgb_official4_seed42", "val_seen_G0_seed42"):
        status_files.extend(sorted(status_dir.glob(f"{prefix}*")))
    if len(status_files) < 20:
        raise RuntimeError(f"unexpected per-shard status coverage: {len(status_files)}")
    for source in status_files:
        if not source.is_file():
            raise RuntimeError(f"unexpected non-file status artifact: {source}")

    (archive / "evaluation").mkdir(parents=True)
    (archive / "status").mkdir()
    os.replace(official, archive / "evaluation" / official.name)
    os.replace(g0, archive / "evaluation" / g0.name)
    for source in status_files:
        os.replace(source, archive / "status" / source.name)

    copied = []
    for name in (
        "correctnav_fis_experiment_pipeline.json",
        "correctnav_fis_experiment_pipeline.log",
        "correctnav_fis_final_remote_tests.json",
        "correctnav_fis_final_remote_tests.log",
    ):
        source = status_root / name
        if source.is_file():
            target = archive / f"at_stop_{name}"
            shutil.copy2(source, target)
            copied.append(target.name)

    reason = {
        "schema": "nav3r-correctnav-fis-invalid-evidence/v1",
        "status": "invalid_archived",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "reason": (
            "Evaluator omitted VLN-CE nDTW/SDTW measures and substituted zeros; "
            "outputs are forbidden for selection or formal claims."
        ),
        "affected_trials": [official.name, g0.name],
        "service_state_before_archive": service,
        "official4_episode_count": official_summary.get("episode_count"),
        "official4_recorded_ndtw": 0.0,
        "official4_recorded_sdtw": 0.0,
        "g0_partial_shards": [path.name for path in g0_jsonl],
        "moved_status_file_count": len(status_files),
        "copied_controller_evidence": copied,
        "recoverable": True,
        "deleted_files": 0,
    }
    (archive / "reason.json").write_text(
        json.dumps(reason, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    files = sorted(
        path for path in archive.rglob("*")
        if path.is_file() and path.name != "SHA256SUMS"
    )
    sums = "".join(
        f"{sha256(path)}  {path.relative_to(archive).as_posix()}\n"
        for path in files
    )
    (archive / "SHA256SUMS").write_text(sums, encoding="utf-8")
    print(
        json.dumps(
            {
                "status": "complete",
                "archive": str(archive),
                "file_count": len(files),
                "total_bytes": sum(path.stat().st_size for path in files),
                "sha256sums_sha256": sha256(archive / "SHA256SUMS"),
                "deleted_files": 0,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
