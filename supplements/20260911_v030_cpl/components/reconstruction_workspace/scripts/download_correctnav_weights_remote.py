#!/usr/bin/env python3
"""Download a public AnyShare checkpoint directly on the remote machine.

The script never stages model data on the local workstation.  It resolves the
anonymous share, lists the shared folder, obtains short-lived signed URLs, and
supports resuming partially downloaded files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import requests
import urllib3


DEFAULT_HOST = "https://disk.pku.edu.cn"
DEFAULT_SHARE_ID = "AAFD453AC93DEE4A5F8C84C14CC73D0AC1"


class AnyShareClient:
    def __init__(self, host: str, share_id: str) -> None:
        self.host = host.rstrip("/")
        self.share_id = share_id
        self.session = requests.Session()
        self.token = ""

    def refresh(self) -> None:
        response = self.session.get(
            f"{self.host}/link/{self.share_id}",
            allow_redirects=False,
            timeout=60,
        )
        response.raise_for_status()
        cookie_name = f"link_token:{self.share_id}"
        token = self.session.cookies.get(cookie_name)
        if not token:
            raise RuntimeError(f"Share page did not issue {cookie_name}")
        self.token = token
        self.session.headers.update(
            {
                "Authorization": f"Bearer {self.token}",
                "X-Language": "zh-CN",
            }
        )

    def _ensure_token(self) -> None:
        if not self.token:
            self.refresh()

    def entry(self) -> dict[str, Any]:
        self._ensure_token()
        response = self.session.get(
            f"{self.host}/api/efast/v1/entry-item", timeout=60
        )
        response.raise_for_status()
        entries = response.json()
        if len(entries) != 1 or entries[0].get("type") != "folder":
            raise RuntimeError(f"Expected one shared folder, got: {entries!r}")
        return entries[0]

    def list_files(self, docid: str) -> list[dict[str, Any]]:
        self._ensure_token()
        response = self.session.post(
            f"{self.host}/api/efast/v1/dir/list",
            json={"docid": docid, "by": "name", "sort": "asc"},
            timeout=60,
        )
        response.raise_for_status()
        payload = response.json()
        if payload.get("dirs"):
            raise RuntimeError("Nested folders are not supported by this downloader")
        return payload.get("files", [])

    def signed_url(self, item: dict[str, Any]) -> str:
        self._ensure_token()
        response = self.session.post(
            f"{self.host}/api/efast/v1/file/osdownload",
            json={
                "docid": item["docid"],
                "authtype": "QUERY_STRING",
                "savename": item["name"],
                "usehttps": True,
                "rev": "",
            },
            timeout=60,
        )
        if response.status_code in {401, 403}:
            self.refresh()
            return self.signed_url(item)
        response.raise_for_status()
        authrequest = response.json()["authrequest"]
        if len(authrequest) != 2 or authrequest[0] != "GET":
            raise RuntimeError(f"Unexpected authrequest: {authrequest!r}")
        return authrequest[1]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_one(
    client: AnyShareClient,
    item: dict[str, Any],
    output_dir: Path,
    retries: int = 8,
) -> dict[str, Any]:
    name = item["name"]
    expected_size = int(item["size"])
    final_path = output_dir / name
    partial_path = output_dir / f"{name}.part"

    if final_path.exists() and final_path.stat().st_size == expected_size:
        print(f"[skip] {name} ({expected_size} bytes)", flush=True)
    else:
        if final_path.exists():
            final_path.replace(partial_path)

        for attempt in range(1, retries + 1):
            current_size = partial_path.stat().st_size if partial_path.exists() else 0
            if current_size > expected_size:
                raise RuntimeError(
                    f"Partial file is larger than expected: {partial_path}"
                )
            headers = {"Range": f"bytes={current_size}-"} if current_size else {}
            signed_url = client.signed_url(item)
            print(
                f"[download] {name} attempt={attempt} "
                f"resume={current_size}/{expected_size}",
                flush=True,
            )
            try:
                with requests.get(
                    signed_url,
                    headers=headers,
                    stream=True,
                    timeout=(60, 300),
                    verify=False,
                ) as response:
                    if current_size and response.status_code == 200:
                        current_size = 0
                        partial_path.unlink(missing_ok=True)
                    elif response.status_code not in {200, 206}:
                        response.raise_for_status()

                    mode = "ab" if current_size else "wb"
                    with partial_path.open(mode) as stream:
                        for chunk in response.iter_content(chunk_size=8 * 1024 * 1024):
                            if chunk:
                                stream.write(chunk)
            except (requests.RequestException, OSError) as exc:
                print(f"[retry] {name}: {exc}", flush=True)
                time.sleep(min(5 * attempt, 30))
                client.refresh()
                continue

            actual_size = partial_path.stat().st_size
            if actual_size == expected_size:
                os.replace(partial_path, final_path)
                break
            print(
                f"[retry] {name}: size {actual_size} != {expected_size}",
                flush=True,
            )
            time.sleep(min(5 * attempt, 30))
        else:
            raise RuntimeError(f"Failed to download {name} after {retries} attempts")

    return {
        "name": name,
        "size": expected_size,
        "sha256": sha256_file(final_path),
        "docid": item["docid"],
        "rev": item["rev"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--share-id", default=DEFAULT_SHARE_ID)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--list-only",
        action="store_true",
        help="Print the anonymous share manifest without downloading files.",
    )
    args = parser.parse_args()

    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    args.output.mkdir(parents=True, exist_ok=True)

    client = AnyShareClient(args.host, args.share_id)
    client.refresh()
    entry = client.entry()
    files = client.list_files(entry["id"])
    print(
        f"[manifest] folder={entry['name']} files={len(files)} "
        f"bytes={sum(int(item['size']) for item in files)}",
        flush=True,
    )

    if args.list_only:
        print(
            json.dumps(
                {
                    "source": f"{args.host}/link/{args.share_id}",
                    "share_id": args.share_id,
                    "entry": entry,
                    "total_size": sum(int(item["size"]) for item in files),
                    "files": [
                        {
                            "name": item["name"],
                            "size": int(item["size"]),
                            "docid": item["docid"],
                            "rev": item["rev"],
                        }
                        for item in files
                    ],
                },
                ensure_ascii=False,
                indent=2,
            ),
            flush=True,
        )
        return

    records = [download_one(client, item, args.output) for item in files]
    manifest = {
        "source": f"{args.host}/link/{args.share_id}",
        "share_id": args.share_id,
        "entry": entry,
        "downloaded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "total_size": sum(record["size"] for record in records),
        "files": records,
    }
    manifest_path = args.output / "download_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[done] {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
