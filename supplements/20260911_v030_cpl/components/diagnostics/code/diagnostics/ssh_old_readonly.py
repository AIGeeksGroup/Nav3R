#!/usr/bin/env python3
"""Run a fixed read-only inventory command on the legacy Nav3R host."""

from __future__ import annotations

import getpass

import paramiko


HOST = "183.131.35.27"
PORTS = (56236, 56237)
USER = "ubuntu"
COMMAND = r"""
hostname
find /home/ubuntu /mnt /data -maxdepth 8 -type f -name 'run_mtu3d_objectnav_ab.py' -exec sha256sum {} + 2>/dev/null | head -200
"""


def main() -> None:
    password = getpass.getpass("Password: ")
    last_error: Exception | None = None
    for port in PORTS:
        client = paramiko.SSHClient()
        client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        try:
            client.connect(
                HOST,
                port=port,
                username=USER,
                password=password,
                timeout=15,
                banner_timeout=15,
                auth_timeout=15,
            )
            _, stdout, stderr = client.exec_command(COMMAND, timeout=120)
            print(f"PORT={port}")
            print(stdout.read().decode(errors="replace"))
            error_text = stderr.read().decode(errors="replace")
            if error_text:
                print(error_text)
            client.close()
            return
        except Exception as error:  # pragma: no cover - host dependent
            last_error = error
            client.close()
    raise SystemExit(f"all ports failed: {last_error!r}")


if __name__ == "__main__":
    main()
