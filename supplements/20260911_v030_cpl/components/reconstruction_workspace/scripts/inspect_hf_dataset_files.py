#!/usr/bin/env python3
"""Print Hugging Face dataset repository file metadata as JSON."""

from __future__ import annotations

import argparse
import json

from huggingface_hub import HfApi


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("repo_id")
    args = parser.parse_args()
    info = HfApi().dataset_info(args.repo_id, files_metadata=True)
    files = []
    for sibling in info.siblings:
        lfs = getattr(sibling, "lfs", None)
        files.append(
            {
                "name": sibling.rfilename,
                "size": sibling.size,
                "lfs": lfs,
            }
        )
    print(
        json.dumps(
            {
                "repo_id": args.repo_id,
                "revision": info.sha,
                "files": files,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
