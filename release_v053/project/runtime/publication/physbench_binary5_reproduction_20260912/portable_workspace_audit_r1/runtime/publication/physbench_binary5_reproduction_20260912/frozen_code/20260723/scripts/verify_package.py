#!/usr/bin/env python3
"""Verify every packaged artifact listed in SHA256SUMS."""

from __future__ import annotations

import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "SHA256SUMS"
EXTERNAL_WEIGHT_FILES = {
    "model/model.safetensors",
    "dependencies/mvsplat/re10k.ckpt",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    failed = 0
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, relative = line.split("  ", 1)
        path = ROOT / relative
        if not path.is_file() and relative in EXTERNAL_WEIGHT_FILES:
            print(f"EXTERNAL  {relative}")
            continue
        actual = sha256_file(path) if path.is_file() else "MISSING"
        ok = actual == expected
        print(f"{'OK' if ok else 'FAIL'}  {relative}")
        failed += int(not ok)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
