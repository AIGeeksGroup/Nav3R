#!/usr/bin/env python3
"""Run dependency-light persistent-zplusm tests without requiring pytest."""

from __future__ import annotations

import runpy
from pathlib import Path
import sys


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    namespace = runpy.run_path(
        str(root / "nav3r" / "tests" / "test_zplusm_persistent_stream.py")
    )
    tests = sorted(name for name in namespace if name.startswith("test_"))
    for name in tests:
        namespace[name]()
    print(f"persistent_tests_passed={len(tests)}")


if __name__ == "__main__":
    main()
