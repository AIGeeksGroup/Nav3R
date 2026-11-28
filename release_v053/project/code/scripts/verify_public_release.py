#!/usr/bin/env python3
"""Fail if the public tree contains secrets, model/data artifacts or huge files."""

from __future__ import annotations

import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
IGNORED_PARTS = {".git", "__pycache__", ".pytest_cache"}
BLOCKED_SUFFIXES = {
    ".pt", ".pth", ".ckpt", ".safetensors", ".bin", ".onnx",
    ".npy", ".npz", ".ply", ".pcd", ".obj", ".glb", ".pkl",
    ".pickle", ".h5", ".tar", ".gz", ".zip", ".7z", ".pem", ".key",
    ".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx",
}
BLOCKED_NAMES = {
    ".env", "id_rsa", "id_ed25519", ".codex_" + "nav3r_phase3_rsa",
}
TEXT_SUFFIXES = {
    ".py", ".sh", ".md", ".txt", ".json", ".yaml", ".yml",
    ".toml", ".ini", ".cfg", ".gitignore", ".gitattributes",
}
SECRET_PATTERNS = {
    "private_key": re.compile(r"BEGIN [A-Z ]*PRIVATE KEY"),
    "github_token": re.compile(r"(?:ghp_|github_pat_)[A-Za-z0-9_]{20,}"),
    "hf_token": re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    "private_server_path": re.compile(
        r"/opt/data/" + r"gaomingju|/root/userdata/" + r"Nav3R"
    ),
    "private_server_address": re.compile(r"183\.131\.35" + r"\.27"),
}


def main() -> None:
    problems: list[str] = []
    files = 0
    total_bytes = 0
    for path in ROOT.rglob("*"):
        if not path.is_file() or any(part in IGNORED_PARTS for part in path.parts):
            continue
        files += 1
        size = path.stat().st_size
        total_bytes += size
        rel = path.relative_to(ROOT)
        if (
            path.name in BLOCKED_NAMES
            or path.name.endswith("_rsa")
            or path.name.endswith("_rsa.pub")
            or path.suffix.lower() in BLOCKED_SUFFIXES
        ):
            problems.append(f"blocked artifact: {rel}")
        if size > 50 * 1024 * 1024:
            problems.append(f"file exceeds 50 MiB: {rel}")
        if size <= 5 * 1024 * 1024:
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            for label, pattern in SECRET_PATTERNS.items():
                if pattern.search(text):
                    problems.append(f"{label}: {rel}")
    if problems:
        raise SystemExit("public release verification failed:\n- " + "\n- ".join(problems))
    print(f"public_release_ok files={files} size_mib={total_bytes / 1024**2:.2f}")


if __name__ == "__main__":
    main()
