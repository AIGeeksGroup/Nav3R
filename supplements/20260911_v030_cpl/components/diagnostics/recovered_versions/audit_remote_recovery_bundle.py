#!/usr/bin/env python3
"""Audit the authentic V182/V187/V189/V191 recovery index on H100-1."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path


ROOT = Path(
    "/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/"
    "physbench_nav3r_objectnav_20260814"
)
RECOVERY = ROOT / "runtime/publication/recovery_v182_v191_20260831"
HF_ROOT = RECOVERY / "large_assets/hf_publication_payload"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_stats(root: Path) -> dict[str, int]:
    files = videos = point_caches = total_bytes = 0
    for directory, _, names in os.walk(root):
        base = Path(directory)
        for name in names:
            path = base / name
            files += 1
            total_bytes += path.stat().st_size
            videos += int(path.suffix.lower() == ".mp4")
            point_caches += int(path.suffix.lower() == ".pt")
    return {
        "files": files,
        "bytes": total_bytes,
        "videos": videos,
        "point_cache_files": point_caches,
    }


errors: list[str] = []


def check_file(relpath: str, expected: str) -> dict[str, object]:
    path = RECOVERY / relpath
    if not path.is_file():
        errors.append(f"missing file: {relpath}")
        return {"path": str(path), "exists": False, "expected_sha256": expected}
    actual = sha256(path)
    if actual != expected:
        errors.append(f"SHA mismatch: {relpath}: {actual} != {expected}")
    return {
        "path": str(path),
        "exists": True,
        "bytes": path.stat().st_size,
        "sha256": actual,
        "expected_sha256": expected,
        "passed": actual == expected,
    }


code = {
    "v187_formal_runner": check_file(
        "code/v187_formal/code/scripts/run_mtu3d_objectnav_ab.py",
        "17ad9d19946f46b5af8983541d3e1500082a7356b8c6dd7180b95e7bc1e7e288",
    ),
    "v187_historical_source": check_file(
        "historical_sources/v187/run_mtu3d_objectnav_ab.formal.py",
        "17ad9d19946f46b5af8983541d3e1500082a7356b8c6dd7180b95e7bc1e7e288",
    ),
    "v187_objectnav_online": check_file(
        "code/v187_formal/code/nav3r/navigation/objectnav_online.py",
        "053d9579ccb7fd349427bf2d0e932f2730eac014db59f8a8266fe3edfc924b94",
    ),
    "v187_worker": check_file(
        "code/v187_formal/code/scripts/mtu3d_objectnav_worker.py",
        "9a5ee91d3c55d8cab17d83b12d9d69a4e83a40ca004cee4d02573d9bfd8e4e79",
    ),
    "v187_low_level_launcher": check_file(
        "code/v187_formal/code/scripts/run_objectnav_v26_eval_h100.sh",
        "46e9ded95b6dcd6d9b15d402e0bee9174489484cb3ee57a1948ccefdd3f5221e",
    ),
    "v189_formal_analyzer": check_file(
        "historical_sources/v189/analyze_objectnav_v189_v187_full_ablation66.formal.py",
        "cd29d8a26a2ebda87454ff02f0e5ce8e16c924073f11a056729627d6d983386d",
    ),
    "v189_amended_analyzer": check_file(
        "code/v189/analyze_objectnav_v189_v187_full_ablation66.py",
        "0b2b6f4d7b013930f6b2ec5071e4e3ad909c6dba4baf8ba4c57ab5251ba56a05",
    ),
    "v191_selection_builder": check_file(
        "code/v191/build_v191_fresh320_selection.py",
        "b8e9cf268197dcf4c9a5ceee68248fa787a0445ab884b09d1ccb82ecf4810ec4",
    ),
    "v191_analyzer": check_file(
        "code/v191/analyze_objectnav_v191_full386.py",
        "48c3eb6e33b2f5a03e086c850a4caf0bdd8852e337476629c02027c3a22ff9fa",
    ),
    "v191_analyzer_test": check_file(
        "code/v191/test_analyze_objectnav_v191_full386.py",
        "d6fd11128baeacc29c6d555058ba847a39e440ad013d9e9168b609c14a0f8ae8",
    ),
}

weights_expected = {
    "v182_offline/final_seed42/best_adapter_v182.pt":
        "b5c52fb5ac74665821a9cd9579c5ed0aeb739e0fa061f35a9b5a5a7e9ac28ccc",
    "v182_offline/final_seed123/best_adapter_v182.pt":
        "39650eb345273cb70ae827b91219573d3696d617a6480ea29b5afff3308b437b",
    "v182_offline/final_seed777/best_adapter_v182.pt":
        "29e89bdd39c2b6f1bcccaf39c4cd0f14764d006e61fffe0a9aa88dd2be701474",
    "v182_offline/source_seed42/best_source_v182.pt":
        "5660f14332e9cf566ab40c4301d30b0df4956b4f736fa752dc9140e91d98aa2b",
    "v182_offline/source_seed123/best_source_v182.pt":
        "9a9dcf098d71701ba4baf543d29edd239ebe753f199735714906cded33f47baf",
    "v182_offline/source_seed777/best_source_v182.pt":
        "da1504698cf91d0794925745db1cb904f74672f003f24adc321fe76ed600a353",
    "v182_offline/task_adapter_v132/best_objectnav_task_adapter.pt":
        "ff3964eac22a0ccc0f845512f50c9f5eb2697968876ba7498f4313879ac3fe45",
}
weights: dict[str, object] = {}
for relpath, expected in weights_expected.items():
    path = HF_ROOT / relpath
    if not path.is_file():
        errors.append(f"missing weight: {relpath}")
        weights[relpath] = {"exists": False, "expected_sha256": expected}
        continue
    actual = sha256(path)
    if actual != expected:
        errors.append(f"weight SHA mismatch: {relpath}")
    weights[relpath] = {
        "exists": True,
        "bytes": path.stat().st_size,
        "sha256": actual,
        "expected_sha256": expected,
        "passed": actual == expected,
    }

training_cache = RECOVERY / "large_assets/v182_training_cache"
training_contract_expected = {
    "teacher_labels_complete600.jsonl":
        "e3b342d2ac8f91a94f35384758b9f85781f00e6c48987fcf64f11bf401cc31b6",
    "collection_report.json":
        "80c32053013efbacbda249a5e14022eda916ebbaff924eee331b347a9fbd8d8f",
    "cache_audit.json":
        "f3d1886db80bce2370d9f44a6990419943d09eb71354d82c24bf70d4dba7f3ec",
}
training_contract: dict[str, object] = {}
for relpath, expected in training_contract_expected.items():
    path = training_cache / relpath
    actual = sha256(path) if path.is_file() else None
    if actual != expected:
        errors.append(f"training contract mismatch: {relpath}")
    training_contract[relpath] = {
        "exists": path.is_file(),
        "sha256": actual,
        "expected_sha256": expected,
        "passed": actual == expected,
    }

run_roots = {
    "v187_main66": (RECOVERY / "original_runs/v187_main66", 132),
    "v187_coordinate66": (RECOVERY / "original_runs/v187_coordinate66", 66),
    "v189_ablation66": (RECOVERY / "original_runs/v189_ablation66", 462),
    "v191_fresh320_full386": (RECOVERY / "original_runs/v191_fresh320_full386", 960),
}
original_runs: dict[str, object] = {}
for name, (path, expected_videos) in run_roots.items():
    stats = tree_stats(path)
    stats["path"] = str(path)
    stats["resolved_path"] = str(path.resolve())
    stats["expected_videos"] = expected_videos
    stats["video_count_passed"] = stats["videos"] == expected_videos
    if not stats["video_count_passed"]:
        errors.append(f"video count mismatch: {name}: {stats['videos']} != {expected_videos}")
    original_runs[name] = stats

hf_audit_path = RECOVERY / "audits/hf_current_full_audit.json"
hf_audit = json.loads(hf_audit_path.read_text(encoding="utf-8"))
if not hf_audit.get("passed") or hf_audit.get("errors"):
    errors.append("full Hugging Face audit did not pass")

payload = {
    "schema": "nav3r-v182-v187-v189-v191-authenticity-recovery/v1",
    "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    "recovery_root": str(RECOVERY),
    "identity_statement": {
        "v182": "three independently trained adapters; seed123 was preselected for all online runs",
        "v187": "66-episode baseline/correct plus independent 66-episode coordinate intervention",
        "v189": "same v182 seed123 adapter and same v187 identities; seven added causal controls",
        "v191": "same v182 seed123 adapter; 320 fresh episodes plus the prior 66 for a 386-episode aggregate",
    },
    "online_adapter_seed": 123,
    "online_adapter_sha256":
        "39650eb345273cb70ae827b91219573d3696d617a6480ea29b5afff3308b437b",
    "code": code,
    "weights": weights,
    "v182_training_cache": {
        "path": str(training_cache),
        "resolved_path": str(training_cache.resolve()),
        "stats": tree_stats(training_cache),
        "contract_files": training_contract,
    },
    "original_runs": original_runs,
    "hugging_face_full_audit": hf_audit,
    "historical_source_boundary": {
        "v187": "formal source restored byte-exact to preregistered SHA; matching 2026-08-23 CPython 3.9 bytecode also preserved",
        "v189": "formal preregistered analyzer restored byte-exact; amended analyzer retained separately because it fixes action/action_id input-schema compatibility without changing preregistered metrics or gates",
    },
    "errors": errors,
    "passed": not errors,
}

output = RECOVERY / "audits/authenticity_recovery_manifest.json"
output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(payload, ensure_ascii=False, indent=2))
raise SystemExit(0 if not errors else 1)
