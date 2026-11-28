"""Launch Nav3R locally on a CUDA machine or proxy it from the remote L40S."""

from __future__ import annotations

import argparse
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent
REMOTE_HOST = os.getenv("NAV3R_REMOTE_HOST", "")
REMOTE_SSH_PORT = int(os.getenv("NAV3R_REMOTE_SSH_PORT", "22"))
REMOTE_USER = os.getenv("NAV3R_REMOTE_USER", "root")
REMOTE_REPO = os.getenv("NAV3R_REMOTE_REPO", "/workspace/Nav3R")
SSH_KEY = Path(
    os.getenv(
        "NAV3R_SSH_KEY",
        str(Path.home() / ".ssh" / "nav3r_zplusm_demo_rsa"),
    )
).expanduser()


def _has_local_cuda_runtime() -> bool:
    try:
        import gradio  # noqa: F401
        import safetensors  # noqa: F401
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def _ssh_base() -> list[str]:
    ssh = shutil.which("ssh")
    if ssh is None:
        raise RuntimeError("未找到 ssh.exe；请启用 Windows OpenSSH 客户端。")
    if not SSH_KEY.exists():
        raise RuntimeError(f"未找到远程机 SSH 密钥：{SSH_KEY}")
    return [
        ssh,
        "-i",
        str(SSH_KEY),
        "-p",
        str(REMOTE_SSH_PORT),
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        "ConnectTimeout=15",
    ]


def _remote_target() -> str:
    if not REMOTE_HOST:
        raise RuntimeError(
            "Remote mode requires NAV3R_REMOTE_HOST. "
            "Set NAV3R_REMOTE_SSH_PORT/NAV3R_REMOTE_USER as needed."
        )
    return f"{REMOTE_USER}@{REMOTE_HOST}"


def _ensure_remote_demo(remote_port: int) -> None:
    log_path = f"/tmp/nav3r_zplusm_demo_{remote_port}.log"
    pid_path = f"/tmp/nav3r_zplusm_demo_{remote_port}.pid"
    remote_command = (
        f"cd {REMOTE_REPO} && "
        f"if curl -fsS --max-time 2 http://127.0.0.1:{remote_port}/ >/dev/null; then "
        "echo NAV3R_DEMO_READY; "
        "else "
        f"nohup .venv/bin/python -m nav3r.visualization.zplusm_app "
        f"--server-name 127.0.0.1 --server-port {remote_port} "
        f">{log_path} 2>&1 </dev/null & echo $! >{pid_path}; "
        "READY=0; "
        "for i in $(seq 1 90); do "
        f"if curl -fsS --max-time 2 http://127.0.0.1:{remote_port}/ >/dev/null; "
        "then READY=1; break; fi; sleep 2; done; "
        "if [ \"$READY\" = 1 ]; then echo NAV3R_DEMO_READY; "
        f"else echo NAV3R_DEMO_FAILED; tail -n 30 {log_path}; exit 1; fi; "
        "fi"
    )
    result = subprocess.run(
        [*_ssh_base(), _remote_target(), remote_command],
        cwd=REPO_ROOT,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        timeout=210,
        check=False,
    )
    if result.returncode != 0 or "NAV3R_DEMO_READY" not in result.stdout:
        details = (result.stdout + "\n" + result.stderr).strip()
        raise RuntimeError(f"远程 Demo 启动失败：\n{details}")


def _find_free_local_port(preferred: int) -> int:
    for port in range(int(preferred), int(preferred) + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise RuntimeError(f"本机端口 {preferred} 到 {preferred + 19} 均被占用。")


def _wait_for_local_tunnel(process: subprocess.Popen[bytes], local_port: int) -> None:
    url = f"http://127.0.0.1:{local_port}/"
    for _ in range(40):
        if process.poll() is not None:
            raise RuntimeError(f"SSH 隧道提前退出，退出码：{process.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=1) as response:
                if response.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError("SSH 隧道已建立，但本机未能访问远程 Demo。")


def _run_remote_demo(
    preferred_local_port: int,
    remote_port: int,
    open_browser: bool,
    check_only: bool = False,
) -> None:
    print("本机未使用任何模型依赖；正在启动远程 L40S 上的 Nav3R zplusm Demo……")
    _ensure_remote_demo(remote_port)
    local_port = _find_free_local_port(preferred_local_port)
    forward = f"127.0.0.1:{local_port}:127.0.0.1:{remote_port}"
    tunnel_command = [
        *_ssh_base(),
        "-o",
        "ExitOnForwardFailure=yes",
        "-o",
        "ServerAliveInterval=30",
        "-N",
        "-L",
        forward,
        _remote_target(),
    ]
    tunnel = subprocess.Popen(
        tunnel_command,
        cwd=REPO_ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    try:
        _wait_for_local_tunnel(tunnel, local_port)
        url = f"http://127.0.0.1:{local_port}"
        print(f"Demo 已就绪：{url}")
        print("推理在远程 L40S 上执行；请保持本窗口开启，按 Ctrl+C 关闭本机隧道。")
        if open_browser:
            webbrowser.open(url)
        if check_only:
            print("远程服务与 SSH 隧道检查通过。")
        else:
            tunnel.wait()
    except KeyboardInterrupt:
        print("\n正在关闭本机 SSH 隧道……")
    finally:
        if tunnel.poll() is None:
            tunnel.terminate()
            try:
                tunnel.wait(timeout=5)
            except subprocess.TimeoutExpired:
                tunnel.kill()


def main() -> None:
    parser = argparse.ArgumentParser(description="Nav3R zplusm reconstruction demo launcher")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--remote", action="store_true", help="强制使用远程 L40S")
    mode.add_argument("--local", action="store_true", help="强制使用本机 CUDA 环境")
    parser.add_argument("--port", type=int, default=7860, help="本机浏览器访问端口")
    parser.add_argument(
        "--remote-port",
        type=int,
        default=7860,
        help="远程 Demo 监听端口",
    )
    parser.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    parser.add_argument(
        "--check",
        action="store_true",
        help="仅检查远程服务和隧道，成功后立即退出",
    )
    args, local_app_args = parser.parse_known_args()

    run_locally = args.local or (not args.remote and _has_local_cuda_runtime())
    if run_locally:
        sys.argv = [
            sys.argv[0],
            "--server-port",
            str(args.port),
            *local_app_args,
        ]
        from nav3r.visualization.zplusm_app import main as run_local_app

        run_local_app()
        return

    _run_remote_demo(
        preferred_local_port=args.port,
        remote_port=args.remote_port,
        open_browser=not args.no_browser,
        check_only=args.check,
    )


if __name__ == "__main__":
    main()
