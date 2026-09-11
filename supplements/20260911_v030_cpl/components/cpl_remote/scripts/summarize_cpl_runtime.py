#!/usr/bin/env python3
"""Summarize completed rollout wall times for capacity planning."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("roots", type=Path, nargs="+")
    args = parser.parse_args()
    for root in args.roots:
        files = sorted(root.rglob("records_*.jsonl"))
        rows = [
            json.loads(line)
            for path in files
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        values = sorted(
            float(row["runtime_seconds"])
            for row in rows
            if row.get("status") == "complete" and row.get("runtime_seconds") is not None
        )
        if not values:
            raise RuntimeError(f"no completed runtimes under {root}")
        output = {
            "root": str(root),
            "record_files": len(files),
            "episodes": len(rows),
            "mean_seconds": statistics.mean(values),
            "median_seconds": statistics.median(values),
            "p90_seconds": values[int(0.9 * (len(values) - 1))],
            "serial_hours": sum(values) / 3600.0,
        }
        print(json.dumps(output, ensure_ascii=False))


if __name__ == "__main__":
    main()
