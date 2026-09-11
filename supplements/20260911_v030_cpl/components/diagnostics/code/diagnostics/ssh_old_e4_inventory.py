#!/usr/bin/env python3
"""Read-only inventory of reconstruction assets on the legacy Nav3R host."""

from __future__ import annotations

import getpass

import paramiko


HOST = "183.131.35.27"
PORTS = (56236, 56237)
USER = "ubuntu"
COMMAND = r"""
hostname
for path in \
  /opt/data/gaomingju/Nav3R0805/data/7scenes \
  /opt/data/gaomingju/Nav3R0805/data/neural_rgbd \
  /opt/data/gaomingju/data/7scenes \
  /opt/data/gaomingju/data/neural_rgbd; do
  if test -d "$path"; then du -sb "$path"; else echo "ABSENT $path"; fi
done
"""


def main() -> None:
    password = getpass.getpass("Legacy host password: ")
    errors: list[str] = []
    for port in PORTS:
        client = paramiko.SSHClient()
        client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        try:
            client.connect(
                HOST,
                port=port,
                username=USER,
                password=password,
                timeout=20,
                banner_timeout=20,
                auth_timeout=20,
                look_for_keys=False,
                allow_agent=False,
            )
            _, stdout, stderr = client.exec_command(COMMAND, timeout=180)
            print(f"PORT={port}")
            server_key = client.get_transport().get_remote_server_key()
            print(f"HOST_KEY={server_key.get_name()} {server_key.get_base64()}")
            print(stdout.read().decode(errors="replace"))
            stderr_text = stderr.read().decode(errors="replace")
            if stderr_text:
                print(stderr_text)
            status = stdout.channel.recv_exit_status()
            client.close()
            raise SystemExit(status)
        except Exception as error:  # pragma: no cover - host dependent
            errors.append(f"{port}: {error!r}")
            client.close()
    raise SystemExit("all legacy ports failed: " + "; ".join(errors))


if __name__ == "__main__":
    main()
