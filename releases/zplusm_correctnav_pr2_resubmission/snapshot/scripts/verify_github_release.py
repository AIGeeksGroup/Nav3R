#!/usr/bin/env python3
"""Fail if a GitHub package contains credentials, model weights, or huge files."""

from __future__ import annotations

import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_SUFFIXES = {
    ".safetensors",
    ".ckpt",
    ".pth",
    ".pt",
    ".onnx",
    ".bin",
    ".tar",
    ".gz",
    ".zip",
    ".7z",
    ".pem",
    ".key",
}
FORBIDDEN_NAMES = {
    ".codex_nav3r_phase3_rsa",
    ".remote_nav3r_exec.py",
}
TEXT_SUFFIXES = {
    ".py",
    ".sh",
    ".md",
    ".json",
    ".yaml",
    ".yml",
    ".txt",
    ".csv",
    ".toml",
}
PATTERNS = {
    "private key": re.compile(r"BEGIN (?:RSA |OPENSSH )?PRIVATE KEY"),
    "Hugging Face token": re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    "GitHub token": re.compile(r"\bgh[oprsu]_[A-Za-z0-9]{20,}\b"),
    "embedded password": re.compile(
        r"(?i)\b(?:password|passwd)\s*[:=]\s*['\"][^'\"]+['\"]"
    ),
}
MAX_FILE_BYTES = 25 * 1024 * 1024


def main() -> int:
    failures: list[str] = []
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(ROOT).as_posix()
        if ".git" in path.relative_to(ROOT).parts:
            continue
        if path.name in FORBIDDEN_NAMES:
            failures.append(f"forbidden file: {relative}")
        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            failures.append(f"forbidden artifact: {relative}")
        if path.stat().st_size > MAX_FILE_BYTES:
            failures.append(
                f"file exceeds {MAX_FILE_BYTES // (1024 * 1024)} MiB: {relative}"
            )
        if path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for label, pattern in PATTERNS.items():
            if pattern.search(text):
                failures.append(f"{label}: {relative}")

    if failures:
        print("\n".join(f"FAIL  {failure}" for failure in failures))
        return 1
    print("OK  no credentials, model weights, or oversized files detected")
    return 0


if __name__ == "__main__":
    sys.exit(main())
