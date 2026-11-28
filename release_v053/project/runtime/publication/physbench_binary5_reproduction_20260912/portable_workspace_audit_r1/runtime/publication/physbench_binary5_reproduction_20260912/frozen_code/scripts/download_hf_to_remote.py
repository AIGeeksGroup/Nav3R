from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.request
from pathlib import Path

import paramiko


def _open_hf_chunk(
    opener: urllib.request.OpenerDirector,
    url: str,
    start: int,
    end: int,
) -> bytes:
    request = urllib.request.Request(
        url,
        headers={
            "Range": f"bytes={start}-{end}",
            "Accept-Encoding": "identity",
            "User-Agent": "nav3r-navr1-sftp-downloader/1.0",
        },
    )
    with opener.open(request, timeout=180) as response:
        status = getattr(response, "status", response.getcode())
        content_range = response.headers.get("Content-Range", "")
        data = response.read()
    if status != 206:
        raise RuntimeError(f"Server ignored range request: HTTP {status}")
    if not content_range.startswith(f"bytes {start}-{end}/"):
        raise RuntimeError(f"Unexpected Content-Range: {content_range}")
    if len(data) != end - start + 1:
        raise RuntimeError(f"Incomplete chunk: {len(data)}/{end - start + 1}")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download an HF file through the local proxy and write it directly over SFTP"
    )
    parser.add_argument("filename")
    parser.add_argument("expected_size", type=int)
    parser.add_argument(
        "--repo-id",
        default=os.getenv("NAV3R_HF_REPO_ID", "AIGeeksGroup/Nav-R1"),
    )
    parser.add_argument(
        "--revision",
        default=os.getenv("NAV3R_HF_REVISION", "main"),
    )
    parser.add_argument(
        "--remote-dir",
        default=os.getenv("NAV3R_REMOTE_MODEL_DIR", "/workspace/Nav3R/models"),
    )
    parser.add_argument("--host", default=os.getenv("NAV3R_REMOTE_HOST"))
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.getenv("NAV3R_REMOTE_SSH_PORT", "22")),
    )
    parser.add_argument("--user", default=os.getenv("NAV3R_REMOTE_USER", "root"))
    parser.add_argument(
        "--key",
        default=os.getenv("NAV3R_SSH_KEY", str(Path.home() / ".ssh" / "id_rsa")),
    )
    parser.add_argument(
        "--proxy",
        default=os.getenv("NAV3R_DOWNLOAD_PROXY", "http://127.0.0.1:7897"),
    )
    parser.add_argument("--chunk-size", type=int, default=4 * 1024 * 1024)
    parser.add_argument("--retries", type=int, default=100)
    parser.add_argument("--log-file")
    args = parser.parse_args()
    if not args.host:
        parser.error("--host or NAV3R_REMOTE_HOST is required")

    if args.log_file:
        log_path = Path(args.log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_stream = log_path.open("a", encoding="utf-8", buffering=1)
        sys.stdout = log_stream
        sys.stderr = log_stream

    url = (
        f"https://huggingface.co/{args.repo_id}/resolve/{args.revision}/"
        f"{args.filename}?download=true"
    )
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({"http": args.proxy, "https": args.proxy})
    )

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    key = paramiko.RSAKey.from_private_key_file(str(Path(args.key)))
    client.connect(
        hostname=args.host,
        port=args.port,
        username=args.user,
        pkey=key,
        timeout=30,
    )
    try:
        with client.open_sftp() as sftp:
            remote_path = f"{args.remote_dir.rstrip('/')}/{args.filename}"
            remote_parent = str(Path(remote_path).parent).replace("\\", "/")
            client.exec_command(f"mkdir -p {remote_parent!r}")[1].channel.recv_exit_status()
            try:
                existing = int(sftp.stat(remote_path).st_size)
            except FileNotFoundError:
                existing = 0
            if existing > args.expected_size:
                raise ValueError(
                    f"Remote file is larger than expected: {existing} > {args.expected_size}"
                )
            if existing == args.expected_size:
                print(
                    f"complete {args.filename} {existing}/{args.expected_size}",
                    flush=True,
                )
                return

            mode = "r+b" if existing else "wb"
            with sftp.open(remote_path, mode) as remote_file:
                remote_file.seek(existing)
                start = existing
                while start < args.expected_size:
                    end = min(start + args.chunk_size, args.expected_size) - 1
                    for attempt in range(1, args.retries + 1):
                        try:
                            data = _open_hf_chunk(opener, url, start, end)
                            remote_file.write(data)
                            remote_file.flush()
                            start = end + 1
                            print(
                                f"progress {args.filename} {start}/{args.expected_size}",
                                flush=True,
                            )
                            break
                        except Exception as exc:
                            if attempt >= args.retries:
                                raise
                            print(
                                f"retry {args.filename} {start}-{end} "
                                f"attempt={attempt} error={exc}",
                                flush=True,
                            )
                            time.sleep(min(2 + attempt, 15))

            final_size = int(sftp.stat(remote_path).st_size)
            if final_size != args.expected_size:
                raise RuntimeError(
                    f"Remote size mismatch: {final_size} != {args.expected_size}"
                )
    finally:
        client.close()


if __name__ == "__main__":
    main()
