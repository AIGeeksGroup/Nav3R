#!/usr/bin/env python3
"""Build the final content-addressed manifest for the lightweight local bundle."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


IGNORED_DIRECTORY_NAMES = {"__pycache__", ".pytest_cache"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    root = args.root.resolve()
    output = args.output.resolve()
    if not root.is_dir():
        raise SystemExit(f"not a directory: {root}")
    if root not in output.parents:
        raise SystemExit("--output must be inside --root")

    entries: list[tuple[str, int, str]] = []
    for path in sorted(root.rglob("*"), key=lambda item: item.as_posix()):
        if any(part in IGNORED_DIRECTORY_NAMES for part in path.relative_to(root).parts):
            continue
        if path.resolve() == output:
            continue
        if path.is_symlink():
            raise SystemExit(f"symlinks are not allowed in the local bundle: {path}")
        if path.is_file():
            entries.append((sha256_file(path), path.stat().st_size, path.relative_to(root).as_posix()))

    output.parent.mkdir(parents=True, exist_ok=True)
    text = "sha256\tbytes\trelative_path\n" + "".join(
        f"{digest}\t{size}\t{relative}\n" for digest, size, relative in entries
    )
    output.write_text(text, encoding="utf-8", newline="\n")
    print(f"files={len(entries)} bytes={sum(size for _, size, _ in entries)} output={output}")


if __name__ == "__main__":
    main()
