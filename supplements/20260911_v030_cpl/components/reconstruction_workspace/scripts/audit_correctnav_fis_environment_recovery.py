#!/usr/bin/env python3
"""Audit the reconstructed fixed CorrectNav/FIS Python environment on CPU."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


PREPARATION_MANIFEST_SHA256 = (
    "af0370622979b2d81d81ab5df12bc6e514e084c11a52f982b7ce569668292f9d"
)
EXPECTED_VERSIONS = {
    "torch": "2.1.2+cu121",
    "torchvision": "0.16.2",
    "transformers": "4.40.0",
    "peft": "0.10.0",
    "accelerate": "0.29.3",
    "av": "12.0.0",
    "imageio": "2.37.0",
    "Pillow": "10.4.0",
    "decord": "0.6.0",
    "habitat-sim": "0.3.3",
    "habitat-lab": "0.3.3",
    "habitat-baselines": "0.3.3",
}
CRITICAL_MODULES = (
    "torch",
    "torchvision",
    "transformers",
    "peft",
    "accelerate",
    "av",
    "imageio",
    "PIL",
    "decord",
    "habitat_sim",
    "habitat",
    "habitat_baselines.rl.ddppo.policy.resnet_policy",
    "CorrectNav.model.language_model.llava_qwen",
    "nav3r.navigation.correctnav_fis_policy",
    "nav3r_fis.model.training_wrapper",
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def assess_environment(
    *,
    executable: Path,
    expected_executable: Path,
    versions: Mapping[str, str],
    import_checks: Mapping[str, Mapping[str, Any]],
    pip_check_returncode: int,
    pip_check_lines: list[str],
    preparation_status: str,
    preparation_sha256: str,
    host_local_lock: bool,
) -> tuple[str, list[str], str]:
    failures: list[str] = []
    if executable.resolve() != expected_executable.resolve():
        failures.append("python_executable_mismatch")
    if sys.version_info[:2] != (3, 9):
        failures.append("python_major_minor_mismatch")
    for distribution, expected in EXPECTED_VERSIONS.items():
        if versions.get(distribution) != expected:
            failures.append(f"version_mismatch:{distribution}")
    for module, check in import_checks.items():
        if check.get("status") != "passed":
            failures.append(f"import_failed:{module}")
    if preparation_status != "complete":
        failures.append("preparation_manifest_not_complete")
    if preparation_sha256 != PREPARATION_MANIFEST_SHA256:
        failures.append("preparation_manifest_sha256_mismatch")
    if not host_local_lock:
        failures.append("experiment_lock_is_not_host_local")

    accepted_pip_warning = (
        pip_check_returncode != 0
        and len(pip_check_lines) == 1
        and "decord 0.6.0 is not supported on this platform"
        in pip_check_lines[0]
        and import_checks.get("decord", {}).get("status") == "passed"
        and versions.get("decord") == "0.6.0"
    )
    if pip_check_returncode == 0:
        pip_status = "passed"
    elif accepted_pip_warning:
        pip_status = "passed_with_known_decord_platform_metadata_warning"
    else:
        pip_status = "failed"
        failures.append("pip_check_failed")
    return ("complete" if not failures else "failed"), failures, pip_status


def audit(args: argparse.Namespace) -> dict[str, Any]:
    versions: dict[str, str] = {}
    for distribution in EXPECTED_VERSIONS:
        try:
            versions[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            versions[distribution] = "missing"

    import_checks: dict[str, dict[str, Any]] = {}
    for module_name in CRITICAL_MODULES:
        try:
            module = importlib.import_module(module_name)
            module_file = getattr(module, "__file__", None)
            import_checks[module_name] = {
                "status": "passed",
                "module_file": (
                    str(Path(module_file).resolve()) if module_file else None
                ),
            }
        except Exception as exc:  # pragma: no cover - remote environment evidence
            import_checks[module_name] = {
                "status": "failed",
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
    # The CUDA local-version suffix is intentionally exposed by the imported
    # runtime, while the wheel's dist-info metadata records only ``2.1.2``.
    if import_checks.get("torch", {}).get("status") == "passed":
        versions["torch"] = str(importlib.import_module("torch").__version__)

    pip_result = subprocess.run(
        [sys.executable, "-m", "pip", "check"],
        check=False,
        capture_output=True,
        text=True,
    )
    pip_lines = [
        line.strip()
        for line in (pip_result.stdout + "\n" + pip_result.stderr).splitlines()
        if line.strip()
    ]
    preparation = json.loads(args.preparation_manifest.read_text(encoding="utf-8"))
    preparation_sha = file_sha256(args.preparation_manifest)
    pipeline_text = args.experiment_pipeline.read_text(encoding="utf-8")
    host_local_lock = all(
        marker in pipeline_text
        for marker in (
            'RUNTIME_LOCK_ROOT="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/nav3r-correctnav-fis"',
            'LOCK="${RUNTIME_LOCK_ROOT}/correctnav_fis_experiment_pipeline.lock"',
        )
    )
    status, failures, pip_status = assess_environment(
        executable=Path(sys.executable),
        expected_executable=args.expected_python,
        versions=versions,
        import_checks=import_checks,
        pip_check_returncode=pip_result.returncode,
        pip_check_lines=pip_lines,
        preparation_status=str(preparation.get("status")),
        preparation_sha256=preparation_sha,
        host_local_lock=host_local_lock,
    )
    payload = {
        "schema": "nav3r-correctnav-fis-environment-recovery-audit/v1",
        "status": status,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "gpu_work_launched": False,
        "python": {
            "executable": str(Path(sys.executable).resolve()),
            "expected_executable": str(args.expected_python.resolve()),
            "version": sys.version.split()[0],
            "expected_major_minor": "3.9",
        },
        "versions": {
            distribution: {
                "expected": expected,
                "observed": versions.get(distribution),
                "status": (
                    "passed" if versions.get(distribution) == expected else "failed"
                ),
            }
            for distribution, expected in EXPECTED_VERSIONS.items()
        },
        "critical_imports": import_checks,
        "pip_consistency": {
            "status": pip_status,
            "returncode": pip_result.returncode,
            "diagnostics": pip_lines,
        },
        "preparation_manifest": {
            "status": preparation.get("status"),
            "expected_sha256": PREPARATION_MANIFEST_SHA256,
            "observed_sha256": preparation_sha,
        },
        "experiment_runtime_lock": {
            "status": "passed" if host_local_lock else "failed",
            "policy": "host_local_xdg_runtime_or_run_user",
            "pipeline_sha256": file_sha256(args.experiment_pipeline),
        },
        "audit_script_sha256": file_sha256(Path(__file__)),
        "failures": failures,
    }
    if failures:
        raise RuntimeError(json.dumps(payload, ensure_ascii=False))
    return payload


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-python", type=Path, required=True)
    parser.add_argument("--preparation-manifest", type=Path, required=True)
    parser.add_argument("--experiment-pipeline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = audit(args)
    atomic_write_json(args.output, payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
