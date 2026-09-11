#!/usr/bin/env python3
"""Verify the lightweight Git package and an optional downloaded HF payload."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require_file(path: Path) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"missing or empty required file: {path}")


def count(root: Path, suffix: str) -> int:
    return sum(path.is_file() for path in root.rglob(f"*{suffix}"))


def verify_lightweight(root: Path, manifest: dict) -> None:
    required = [
        root / "README.md",
        root / "REPRODUCIBILITY_AUDIT.md",
        root / "code_provenance.json",
        root / "AUTHENTICITY_RECOVERY_MANIFEST.json",
        root / "ORIGINAL_ANALYSIS_REPLAY_AUDIT.json",
        root / "audit_hf_release.py",
        root / "hf_online_audit_20260824.json",
        root / "hf_current_full_audit_20260831.json",
        root / "paths.env.example",
        root / "code_snapshot/nav3r/integration/mtu3d_ptv3_layer34_quality_gate_v182.py",
        root / "code_snapshot/nav3r/integration/mtu3d_ptv3_active_class_safe_v183.py",
        root / "code_snapshot/nav3r/navigation/objectnav_online.py",
        root / "code_snapshot/scripts/train_mtu3d_ptv3_pretrained_ranker_fusion_v44.py",
        root / "code_snapshot/scripts/run_mtu3d_objectnav_ab.py",
        root / "code_snapshot/scripts/mtu3d_objectnav_worker.py",
        root / "historical_sources/v187/run_mtu3d_objectnav_ab.formal.py",
        root / "historical_sources/v189/analyze_objectnav_v189_v187_full_ablation66.formal.py",
        root / "code_snapshot/scripts/run_objectnav_v187_state_synced_confirmatory66_h100.sh",
        root / "launchers/v189_v187_full_ablation66_20260824/preregistration.json",
        root / "launchers/v191_v187_full386_20260824/preregistration.json",
        root / "evidence/v182_offline/v182_three_seed_aggregate.json",
        root / "evidence/v187_online66/dev66_r1/analysis.json",
        root / "evidence/v189_ablation66/analysis.json",
        root / "evidence/v191_full386/analysis.json",
    ]
    for path in required:
        require_file(path)

    aggregate = json.loads(required[-4].read_text(encoding="utf-8"))
    if not aggregate.get("passed"):
        raise RuntimeError("v182 aggregate did not pass")
    selected = aggregate["predeclared_online_seed_selection"]
    if selected["selected_seed"] != manifest["online_selected_seed"]:
        raise RuntimeError("selected v182 seed drifted")
    if selected["selected_adapter_sha256"] != manifest["online_selected_adapter_sha256"]:
        raise RuntimeError("selected v182 adapter SHA drifted")

    for path in required[-3:]:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("status") != "passed":
            raise RuntimeError(f"formal analysis is not passed: {path}")

    provenance = json.loads((root / "code_provenance.json").read_text(encoding="utf-8"))
    for relpath, item in provenance["formal_vs_packaged"].items():
        path = root / relpath
        require_file(path)
        actual = sha256(path)
        if actual != item["packaged_sha256"]:
            raise RuntimeError(f"packaged code SHA drifted for {relpath}: {actual}")

    for relpath, item in provenance["recovered_historical_sources"].items():
        path = root / relpath
        require_file(path)
        actual = sha256(path)
        if actual != item["sha256"]:
            raise RuntimeError(f"historical source SHA drifted for {relpath}: {actual}")

    recovery = json.loads(
        (root / "AUTHENTICITY_RECOVERY_MANIFEST.json").read_text(encoding="utf-8")
    )
    if not recovery.get("passed") or recovery.get("errors"):
        raise RuntimeError("remote authenticity recovery audit did not pass")
    replay = json.loads(
        (root / "ORIGINAL_ANALYSIS_REPLAY_AUDIT.json").read_text(encoding="utf-8")
    )
    if not replay.get("passed"):
        raise RuntimeError("original analysis replay did not pass")
    for name, item in replay.get("comparisons", {}).items():
        if not item.get("byte_exact") or not item.get("json_exact"):
            raise RuntimeError(f"analysis replay drifted for {name}")

    online_audit = json.loads((root / "hf_online_audit_20260824.json").read_text(encoding="utf-8"))
    if not online_audit.get("passed") or online_audit.get("errors"):
        raise RuntimeError("Hugging Face online audit did not pass")
    current_online_audit = json.loads(
        (root / "hf_current_full_audit_20260831.json").read_text(encoding="utf-8")
    )
    if not current_online_audit.get("passed") or current_online_audit.get("errors"):
        raise RuntimeError("current Hugging Face full audit did not pass")


def verify_hf(root: Path, manifest: dict) -> None:
    weights = manifest["v182_final_adapter_sha256"]
    for seed, expected in weights.items():
        path = root / f"v182_offline/final_seed{seed}/best_adapter_v182.pt"
        require_file(path)
        actual = sha256(path)
        if actual != expected:
            raise RuntimeError(f"v182 seed{seed} SHA mismatch: {actual} != {expected}")

    source_weights = manifest["v182_source_adapter_sha256"]
    for seed, expected in source_weights.items():
        path = root / f"v182_offline/source_seed{seed}/best_source_v182.pt"
        require_file(path)
        actual = sha256(path)
        if actual != expected:
            raise RuntimeError(f"v182 source seed{seed} SHA mismatch: {actual} != {expected}")

    task_adapter = root / "v182_offline/task_adapter_v132/best_objectnav_task_adapter.pt"
    require_file(task_adapter)
    actual = sha256(task_adapter)
    expected = manifest["objectnav_v132_task_adapter_sha256"]
    if actual != expected:
        raise RuntimeError(f"v132 task adapter SHA mismatch: {actual} != {expected}")

    for relpath, expected in manifest["hf_shared_inputs_sha256"].items():
        path = root / relpath
        require_file(path)
        actual = sha256(path)
        if actual != expected:
            raise RuntimeError(f"shared input SHA mismatch for {relpath}: {actual} != {expected}")

    roots = {
        "v187_main": root / "v187_online66/main",
        "v187_coordinate": root / "v187_online66/coordinate",
        "v189_new_controls": root / "v189_ablation66/runtime",
        "v191_fresh320": root / "v191_full386/fresh320_runtime",
    }
    for name, path in roots.items():
        expected = int(manifest["conditions"][name]["videos"])
        observed = count(path, ".mp4")
        if observed != expected:
            raise RuntimeError(f"{name} video count {observed} != {expected}")
    total_videos = count(root, ".mp4")
    expected_total = int(manifest["hf_payload_expected_video_count"])
    if total_videos != expected_total:
        raise RuntimeError(f"total video count {total_videos} != {expected_total}")
    require_file(root / "SHA256SUMS")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf-root", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / "release_manifest.json").read_text(encoding="utf-8"))
    verify_lightweight(root, manifest)
    if args.hf_root is not None:
        verify_hf(args.hf_root.resolve(), manifest)
    print("v182/v187/v189/v191 release verification: PASS")


if __name__ == "__main__":
    main()
