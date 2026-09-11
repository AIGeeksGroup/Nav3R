#!/usr/bin/env python3
"""Tar-stream a legacy directory to H100 without storing payload locally."""

from __future__ import annotations

import argparse
import getpass
import hashlib
import json
from pathlib import Path, PurePosixPath
import shlex
import socket
import time

import paramiko

from bridge_legacy_to_h100 import (
    OLD_HOST,
    OLD_HOST_KEY_B64,
    OLD_HOST_KEY_TYPE,
    connect_new,
    connect_old,
)


CHUNK_BYTES = 4 * 1024 * 1024


def run_transport_command(transport: paramiko.Transport, command: str) -> bytes:
    channel = transport.open_session(timeout=30)
    channel.exec_command(command)
    stdout = channel.makefile("rb").read()
    stderr = channel.makefile_stderr("rb").read()
    status = channel.recv_exit_status()
    channel.close()
    if status != 0:
        raise RuntimeError(
            f"legacy command failed status={status}: {command}\n"
            + stderr.decode(errors="replace")
        )
    return stdout


def run_client_command(client: paramiko.SSHClient, command: str) -> bytes:
    _, stdout, stderr = client.exec_command(command, timeout=None)
    payload = stdout.read()
    error = stderr.read()
    status = stdout.channel.recv_exit_status()
    if status != 0:
        raise RuntimeError(
            f"H100 command failed status={status}: {command}\n"
            + error.decode(errors="replace")
        )
    return payload


def parse_sha_manifest(payload: bytes) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for raw_line in payload.decode("utf-8").splitlines():
        digest, path = raw_line.split("  ", 1)
        records.append({"path": path.removeprefix("./"), "sha256": digest})
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--destination", required=True)
    parser.add_argument("--manifest-local", type=Path, required=True)
    args = parser.parse_args()

    source = PurePosixPath(args.source)
    destination = PurePosixPath(args.destination)
    if not source.is_absolute() or not destination.is_absolute():
        parser.error("source and destination must be absolute POSIX paths")
    if source.name != destination.name:
        parser.error("source and destination basenames must match for exact tar extraction")

    repo_root = Path(__file__).resolve().parents[7]
    password = getpass.getpass("Legacy host password: ")
    old_transport = None
    old_sftp = None
    new_client = None
    new_sftp = None
    old_channel = None
    new_channel = None
    started = time.time()
    try:
        old_transport, old_sftp, old_port = connect_old(password)
        new_client, new_sftp = connect_new(repo_root)

        source_q = shlex.quote(str(source))
        source_parent_q = shlex.quote(str(source.parent))
        source_name_q = shlex.quote(source.name)
        destination_q = shlex.quote(str(destination))
        destination_parent_q = shlex.quote(str(destination.parent))

        run_transport_command(old_transport, f"test -d {source_q}")
        run_client_command(new_client, f"test ! -e {destination_q}; mkdir -p {destination_parent_q}")

        old_channel = old_transport.open_session(timeout=30)
        old_channel.exec_command(f"tar -C {source_parent_q} -cf - {source_name_q}")
        new_channel = new_client.get_transport().open_session(timeout=30)
        new_channel.exec_command(f"tar -C {destination_parent_q} -xf -")

        stream_digest = hashlib.sha256()
        stream_bytes = 0
        last_report = time.time()
        while True:
            payload = old_channel.recv(CHUNK_BYTES)
            if not payload:
                break
            new_channel.sendall(payload)
            stream_digest.update(payload)
            stream_bytes += len(payload)
            now = time.time()
            if now - last_report >= 10:
                print(f"streamed_bytes={stream_bytes}", flush=True)
                last_report = now
        new_channel.shutdown_write()
        old_error = old_channel.makefile_stderr("rb").read()
        old_status = old_channel.recv_exit_status()
        new_error = new_channel.makefile_stderr("rb").read()
        new_status = new_channel.recv_exit_status()
        if old_status != 0 or new_status != 0:
            raise RuntimeError(
                "tar stream failed: "
                f"legacy_status={old_status} h100_status={new_status}\n"
                f"legacy_stderr={old_error.decode(errors='replace')}\n"
                f"h100_stderr={new_error.decode(errors='replace')}"
            )

        manifest_command = (
            "set -e; cd {root}; "
            "find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum"
        )
        old_manifest_raw = run_transport_command(
            old_transport,
            manifest_command.format(root=source_q),
        )
        new_manifest_raw = run_client_command(
            new_client,
            manifest_command.format(root=destination_q),
        )
        if old_manifest_raw != new_manifest_raw:
            raise RuntimeError("post-extraction per-file SHA256 manifest mismatch")
        records = parse_sha_manifest(old_manifest_raw)

        stat_command = (
            "set -e; cd {root}; "
            "find . -type f -printf '%s\\n' | awk '{{sum += $1}} END {{print sum+0}}'"
        )
        old_total = int(
            run_transport_command(
                old_transport,
                stat_command.format(root=source_q),
            ).decode().strip()
        )
        new_total = int(
            run_client_command(
                new_client,
                stat_command.format(root=destination_q),
            ).decode().strip()
        )
        if old_total != new_total:
            raise RuntimeError(f"post-extraction total-byte mismatch: {old_total} != {new_total}")

        manifest = {
            "schema": "nav3r-tar-streamed-legacy-to-h100/v1",
            "payload_persisted_locally": False,
            "legacy_host": OLD_HOST,
            "legacy_host_key": f"{OLD_HOST_KEY_TYPE} {OLD_HOST_KEY_B64}",
            "legacy_port": old_port,
            "source": str(source),
            "destination": str(destination),
            "tar_stream_bytes": stream_bytes,
            "tar_stream_sha256": stream_digest.hexdigest(),
            "file_count": len(records),
            "regular_file_bytes": old_total,
            "elapsed_seconds": time.time() - started,
            "files": records,
        }
        serialized = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
        args.manifest_local.parent.mkdir(parents=True, exist_ok=True)
        args.manifest_local.write_bytes(serialized.encode("utf-8"))
        remote_manifest = destination.parent / "processed_hm3d_transfer_manifest.json"
        with new_sftp.file(str(remote_manifest), "wb") as stream:
            stream.write(serialized.encode("utf-8"))
        print(
            json.dumps(
                {
                    "file_count": len(records),
                    "regular_file_bytes": old_total,
                    "tar_stream_bytes": stream_bytes,
                    "elapsed_seconds": manifest["elapsed_seconds"],
                }
            ),
            flush=True,
        )
    finally:
        if old_channel is not None:
            old_channel.close()
        if new_channel is not None:
            new_channel.close()
        if new_sftp is not None:
            new_sftp.close()
        if new_client is not None:
            new_client.close()
        if old_sftp is not None:
            old_sftp.close()
        if old_transport is not None:
            old_transport.close()


if __name__ == "__main__":
    main()
