#!/usr/bin/env python3
"""Read only legacy Python/Open3D environment metadata over pinned-host SSH."""

from __future__ import annotations

import getpass
import importlib.util
from pathlib import Path


BRIDGE_PATH = Path(__file__).with_name("bridge_legacy_to_h100.py")
SPEC = importlib.util.spec_from_file_location("legacy_bridge", BRIDGE_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"cannot import {BRIDGE_PATH}")
BRIDGE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BRIDGE)


def main() -> None:
    password = getpass.getpass("Legacy host password: ")
    transport = None
    try:
        transport, _, port = BRIDGE.connect_old(password)
        channel = transport.open_session(timeout=30)
        command = r'''set -eu
printf 'legacy_port=%s\n' "${SSH_CONNECTION:-unknown}"
for python in \
  /root/userdata/Nav3R/.venv/bin/python \
  /opt/data/gaomingju/Nav3R0805/.venv/bin/python \
  /opt/data/gaomingju/Nav3R0805/venv/bin/python \
  /opt/data/gaomingju/miniconda3/envs/nav3r/bin/python \
  /opt/data/gaomingju/miniconda3/envs/*/bin/python \
  /opt/data/gaomingju/anaconda3/envs/*/bin/python \
  /home/ubuntu/miniconda3/envs/*/bin/python \
  /home/ubuntu/anaconda3/envs/*/bin/python \
  /home/ubuntu/mambaforge/envs/*/bin/python \
  /opt/conda/envs/*/bin/python \
  /usr/bin/python3; do
  test -x "$python" || continue
  result="$($python -c 'import importlib.util,sys; spec=importlib.util.find_spec("open3d"); print(sys.version.split()[0], spec.origin if spec else "MISSING")' 2>/dev/null || true)"
  case "$result" in
    *MISSING|'') ;;
    *)
      version="$($python -c 'import open3d; print(open3d.__version__)' 2>/dev/null || printf IMPORT_FAILED)"
      packages="$($python -c 'import importlib.metadata as m, json; names=("torch","lightning","numpy","scipy","scikit-learn","opencv-python","einops","safetensors","hydra-core"); known={str(d.metadata.get("Name", "")).lower(): d.version for d in m.distributions()}; print(json.dumps({name: known.get(name.lower()) for name in names}, sort_keys=True))' 2>/dev/null || true)"
      printf '%s\t%s\t%s\t%s\n' "$python" "$result" "$version" "$packages"
      ;;
  esac
done
'''
        channel.exec_command(command)
        stdout = channel.makefile("r", -1).read()
        stderr = channel.makefile_stderr("r", -1).read()
        exit_code = channel.recv_exit_status()
        print(f"connected_port={port}")
        print(stdout, end="")
        if stderr:
            print(stderr, end="")
        if exit_code != 0:
            raise SystemExit(exit_code)
    finally:
        if transport is not None:
            transport.close()


if __name__ == "__main__":
    main()
