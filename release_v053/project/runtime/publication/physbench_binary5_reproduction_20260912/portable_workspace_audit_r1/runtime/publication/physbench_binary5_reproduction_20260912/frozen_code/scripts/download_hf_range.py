from __future__ import annotations

import argparse
import os
import time
import urllib.request
from pathlib import Path


def download_in_verified_ranges(
    url: str,
    output_path: str,
    expected_size: int,
    chunk_size: int = 4 * 1024 * 1024,
    retries: int = 100,
) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    existing = output.stat().st_size if output.exists() else 0
    if existing > expected_size:
        raise ValueError(f"Existing file is larger than expected: {existing} > {expected_size}")
    if existing == expected_size:
        print(f"complete {output.name} {existing}/{expected_size}", flush=True)
        return

    proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
    handlers = []
    if proxy:
        handlers.append(urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
    opener = urllib.request.build_opener(*handlers)

    with output.open("ab") as stream:
        start = existing
        while start < expected_size:
            end = min(start + chunk_size, expected_size) - 1
            expected_chunk = end - start + 1
            for attempt in range(1, retries + 1):
                try:
                    request = urllib.request.Request(
                        url,
                        headers={
                            "Range": f"bytes={start}-{end}",
                            "Accept-Encoding": "identity",
                            "User-Agent": "nav3r-navr1-range-downloader/1.0",
                        },
                    )
                    with opener.open(request, timeout=120) as response:
                        status = getattr(response, "status", response.getcode())
                        content_range = response.headers.get("Content-Range", "")
                        data = response.read()
                    if status != 206:
                        raise RuntimeError(f"Server ignored Range request: HTTP {status}")
                    expected_prefix = f"bytes {start}-{end}/"
                    if not content_range.startswith(expected_prefix):
                        raise RuntimeError(f"Unexpected Content-Range: {content_range}")
                    if len(data) != expected_chunk:
                        raise RuntimeError(
                            f"Incomplete chunk {start}-{end}: {len(data)}/{expected_chunk}"
                        )
                    stream.write(data)
                    stream.flush()
                    os.fsync(stream.fileno())
                    start = end + 1
                    print(
                        f"progress {output.name} {start}/{expected_size}",
                        flush=True,
                    )
                    break
                except Exception as exc:
                    if attempt >= retries:
                        raise
                    delay = min(2 + attempt, 15)
                    print(
                        f"retry {output.name} {start}-{end} "
                        f"attempt={attempt} error={exc}",
                        flush=True,
                    )
                    time.sleep(delay)

    actual_size = output.stat().st_size
    if actual_size != expected_size:
        raise RuntimeError(f"Size mismatch after download: {actual_size} != {expected_size}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Reliable HTTP Range downloader")
    parser.add_argument("url")
    parser.add_argument("output")
    parser.add_argument("expected_size", type=int)
    parser.add_argument("--chunk-size", type=int, default=4 * 1024 * 1024)
    parser.add_argument("--retries", type=int, default=100)
    args = parser.parse_args()
    download_in_verified_ranges(
        url=args.url,
        output_path=args.output,
        expected_size=args.expected_size,
        chunk_size=args.chunk_size,
        retries=args.retries,
    )


if __name__ == "__main__":
    main()
