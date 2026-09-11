#!/usr/bin/env python3
"""Atomically record the completed remote CPU regression suite."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--minimum-passed", type=int, default=75)
    args = parser.parse_args()
    root = args.project_root.resolve()
    log = args.log.resolve()
    text = log.read_text(encoding="utf-8", errors="replace")
    matches = re.findall(r"(\d+) passed", text)
    passed = int(matches[-1]) if matches else 0
    if passed < args.minimum_passed or " failed" in text:
        raise RuntimeError("remote regression suite did not pass its strict gate")
    targets = [
        root / "tests",
        root / "nav3r/tests/test_correctnav_bridge.py",
        root / "nav3r/tests/test_r2r_closed_loop.py",
    ]
    payload = {
        "schema": "nav3r-correctnav-fis-final-remote-tests/v1",
        "status": "complete",
        "passed": passed,
        "failed": 0,
        "gpu_used": False,
        "log": str(log),
        "log_sha256": hashlib.sha256(log.read_bytes()).hexdigest(),
        "test_root": str((root / "tests").resolve()),
        "test_targets": [str(path.resolve()) for path in targets],
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, output)
    print(
        json.dumps(
            {
                "status": "complete",
                "passed": passed,
                "failed": 0,
                "gpu_used": False,
                "log_sha256": payload["log_sha256"],
            }
        )
    )


if __name__ == "__main__":
    main()
