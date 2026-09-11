#!/usr/bin/env python3
"""Stream a legacy-host directory to H100 without persisting payload locally.

The legacy password is read with getpass and remains in process memory only.
Every regular file is copied in bounded chunks and then re-read from H100 for
SHA256 verification.  Only a small path/size/hash manifest is written locally.
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import json
from pathlib import Path, PurePosixPath
import socket
import stat
import time

import paramiko


OLD_HOST = "183.131.35.27"
OLD_PORTS = (56236, 56237)
OLD_USER = "ubuntu"
OLD_HOST_KEY_TYPE = "ssh-ed25519"
OLD_HOST_KEY_B64 = "AAAAC3NzaC1lZDI1NTE5AAAAIDs/yyhfYDACATMdUSuQcxNzhQ8bHl2SmerSK2Q9R/iw"

NEW_HOST = "52.35.36.139"
NEW_PORT = 49222
NEW_USER = "gaomingju"

CHUNK_BYTES = 8 * 1024 * 1024


def connect_old(password: str) -> tuple[paramiko.Transport, paramiko.SFTPClient, int]:
    errors: list[str] = []
    for port in OLD_PORTS:
        sock: socket.socket | None = None
        transport: paramiko.Transport | None = None
        try:
            sock = socket.create_connection((OLD_HOST, port), timeout=30)
            transport = paramiko.Transport(sock)
            transport.banner_timeout = 30
            transport.auth_timeout = 30
            transport.start_client(timeout=30)
            key = transport.get_remote_server_key()
            if key.get_name() != OLD_HOST_KEY_TYPE or key.get_base64() != OLD_HOST_KEY_B64:
                raise RuntimeError(
                    f"legacy host key mismatch on port {port}: "
                    f"{key.get_name()} {key.get_base64()}"
                )
            transport.auth_password(OLD_USER, password)
            if not transport.is_authenticated():
                raise RuntimeError("legacy password authentication failed")
            return transport, paramiko.SFTPClient.from_transport(transport), port
        except Exception as error:  # pragma: no cover - host dependent
            errors.append(f"{port}: {error!r}")
            if transport is not None:
                transport.close()
            elif sock is not None:
                sock.close()
    raise RuntimeError("all legacy ports failed: " + "; ".join(errors))


def connect_new(repo_root: Path) -> tuple[paramiko.SSHClient, paramiko.SFTPClient]:
    client = paramiko.SSHClient()
    client.load_host_keys(str(repo_root / "runtime/physbench_transfer/known_hosts"))
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    client.connect(
        NEW_HOST,
        port=NEW_PORT,
        username=NEW_USER,
        key_filename=str(repo_root / ".ssh/id_ed25519_h100"),
        look_for_keys=False,
        allow_agent=False,
        timeout=30,
        banner_timeout=30,
        auth_timeout=30,
    )
    return client, client.open_sftp()


def exists(sftp: paramiko.SFTPClient, path: str) -> bool:
    try:
        sftp.lstat(path)
    except FileNotFoundError:
        return False
    return True


def mkdir_parents(sftp: paramiko.SFTPClient, path: PurePosixPath) -> None:
    current = PurePosixPath("/")
    for part in path.parts[1:]:
        current /= part
        current_text = str(current)
        if not exists(sftp, current_text):
            sftp.mkdir(current_text, mode=0o755)
        elif not stat.S_ISDIR(sftp.lstat(current_text).st_mode):
            raise RuntimeError(f"destination parent is not a directory: {current_text}")


def iter_tree(sftp: paramiko.SFTPClient, root: PurePosixPath):
    for item in sorted(sftp.listdir_attr(str(root)), key=lambda value: value.filename):
        path = root / item.filename
        mode = item.st_mode
        if stat.S_ISDIR(mode):
            yield "directory", path, item
            yield from iter_tree(sftp, path)
        elif stat.S_ISREG(mode):
            yield "file", path, item
        else:
            raise RuntimeError(f"unsupported non-regular legacy entry: {path}")


def stream_file(
    old_sftp: paramiko.SFTPClient,
    new_sftp: paramiko.SFTPClient,
    source: PurePosixPath,
    destination: PurePosixPath,
) -> tuple[int, str]:
    digest = hashlib.sha256()
    count = 0
    with old_sftp.file(str(source), "rb") as reader, new_sftp.file(str(destination), "wb") as writer:
        while True:
            payload = reader.read(CHUNK_BYTES)
            if not payload:
                break
            writer.write(payload)
            digest.update(payload)
            count += len(payload)
        writer.flush()

    remote_digest = hashlib.sha256()
    remote_count = 0
    with new_sftp.file(str(destination), "rb") as reader:
        while True:
            payload = reader.read(CHUNK_BYTES)
            if not payload:
                break
            remote_digest.update(payload)
            remote_count += len(payload)
    if remote_count != count or remote_digest.hexdigest() != digest.hexdigest():
        raise RuntimeError(f"post-copy verification failed: {destination}")
    return count, digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--destination", required=True)
    parser.add_argument("--expected-total-bytes", type=int)
    parser.add_argument("--manifest-local", type=Path, required=True)
    args = parser.parse_args()

    source_root = PurePosixPath(args.source)
    destination_root = PurePosixPath(args.destination)
    if not source_root.is_absolute() or not destination_root.is_absolute():
        parser.error("source and destination must be absolute POSIX paths")

    repo_root = Path(__file__).resolve().parents[7]
    password = getpass.getpass("Legacy host password: ")
    old_transport = None
    old_sftp = None
    new_client = None
    new_sftp = None
    started = time.time()
    try:
        old_transport, old_sftp, old_port = connect_old(password)
        new_client, new_sftp = connect_new(repo_root)
        source_attr = old_sftp.lstat(str(source_root))
        if not stat.S_ISDIR(source_attr.st_mode):
            raise RuntimeError(f"legacy source is not a directory: {source_root}")
        if exists(new_sftp, str(destination_root)):
            raise RuntimeError(f"refusing to overwrite existing destination: {destination_root}")
        mkdir_parents(new_sftp, destination_root.parent)
        new_sftp.mkdir(str(destination_root), mode=source_attr.st_mode & 0o777)

        records: list[dict[str, object]] = []
        total_bytes = 0
        for kind, source_path, item in iter_tree(old_sftp, source_root):
            relative = source_path.relative_to(source_root)
            destination_path = destination_root / relative
            if kind == "directory":
                new_sftp.mkdir(str(destination_path), mode=item.st_mode & 0o777)
                continue
            count, digest = stream_file(old_sftp, new_sftp, source_path, destination_path)
            if count != item.st_size:
                raise RuntimeError(
                    f"legacy stat/read size mismatch for {source_path}: "
                    f"stat={item.st_size} copied={count}"
                )
            new_sftp.chmod(str(destination_path), item.st_mode & 0o777)
            records.append(
                {
                    "path": relative.as_posix(),
                    "bytes": count,
                    "sha256": digest,
                }
            )
            total_bytes += count
            print(f"copied files={len(records)} bytes={total_bytes} path={relative.as_posix()}", flush=True)

        if args.expected_total_bytes is not None and total_bytes != args.expected_total_bytes:
            raise RuntimeError(
                f"total byte mismatch: expected={args.expected_total_bytes} actual={total_bytes}"
            )
        manifest = {
            "schema": "nav3r-memory-streamed-legacy-to-h100/v1",
            "payload_persisted_locally": False,
            "legacy_host_key": f"{OLD_HOST_KEY_TYPE} {OLD_HOST_KEY_B64}",
            "legacy_port": old_port,
            "source": str(source_root),
            "destination": str(destination_root),
            "file_count": len(records),
            "total_bytes": total_bytes,
            "elapsed_seconds": time.time() - started,
            "files": records,
        }
        serialized = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
        args.manifest_local.parent.mkdir(parents=True, exist_ok=True)
        args.manifest_local.write_text(serialized, encoding="utf-8")
        with new_sftp.file(str(destination_root.parent / "processed_hm3d_transfer_manifest.json"), "wb") as stream:
            stream.write(serialized.encode("utf-8"))
        print(json.dumps({key: manifest[key] for key in ("file_count", "total_bytes", "elapsed_seconds")}))
    finally:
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
