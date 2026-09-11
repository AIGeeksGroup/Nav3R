from __future__ import annotations

import json
import os
import argparse
import urllib.request


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--repo-id",
        default=os.getenv("NAV3R_HF_REPO_ID", "AIGeeksGroup/Nav-R1"),
    )
    parser.add_argument(
        "--revision",
        default=os.getenv("NAV3R_HF_REVISION", "main"),
    )
    args = parser.parse_args()
    proxy = os.getenv("NAV3R_DOWNLOAD_PROXY", "http://127.0.0.1:7897")
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({"http": proxy, "https": proxy})
    )
    request = urllib.request.Request(
        f"https://huggingface.co/api/models/{args.repo_id}/tree/{args.revision}"
        "?recursive=true&expand=true",
        headers={"User-Agent": "nav3r-navr1-metadata-reader/1.0"},
    )
    with opener.open(request, timeout=120) as response:
        entries = json.load(response)
    for entry in entries:
        lfs = entry.get("lfs") or {}
        print(
            json.dumps(
                {
                    "path": entry.get("path"),
                    "size": entry.get("size"),
                    "sha256": lfs.get("oid"),
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )


if __name__ == "__main__":
    main()
