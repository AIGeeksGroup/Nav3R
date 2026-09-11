#!/usr/bin/env python3
"""Strict, data-safe audit for a resumable partial CorrectNav/FIS eval wave.

The emitted artifact contains aggregate counts and hashes only.  Episode text,
paths, trajectories, and identifiers remain in the remote evaluation files.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.summarize_correctnav_fis_multiseed import (
    canonical_identity,
    metrics,
    validate_evaluation_attestation,
    validate_evaluation_seed,
)


SHARD_PATTERN = re.compile(r"shard(?P<index>\d+)of(?P<count>\d+)\.jsonl$")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json_sha256(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def _dataset_episode_ids_from_gzip(path: Path) -> list[str]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        payload = json.load(handle)
    episodes = payload.get("episodes") if isinstance(payload, Mapping) else None
    if not isinstance(episodes, list) or not episodes:
        raise RuntimeError(f"dataset contains no episodes: {path}")
    episode_ids = [str(episode["episode_id"]) for episode in episodes]
    duplicates = [
        episode_id
        for episode_id, count in Counter(episode_ids).items()
        if count != 1
    ]
    if duplicates:
        raise RuntimeError(
            "dataset episode_id is not unique; strict shard ownership cannot be audited"
        )
    return episode_ids


def _dataset_episode_ids_from_habitat(
    *,
    habitat_data_root: Path,
    habitat_config: Path,
    correctnav_root: Path,
    split: str,
    evaluation_seed: int,
) -> list[str]:
    """Load the exact Dataset episode order used before evaluator sharding."""
    correctnav_root_string = str(correctnav_root.resolve())
    if correctnav_root_string not in sys.path:
        sys.path.insert(0, correctnav_root_string)
    import habitat
    from habitat.config.read_write import read_write
    from config_utils import r2r_w_config

    config = r2r_w_config(
        path=str(habitat_config.resolve()), stage=split, img_size=384
    )
    with read_write(config):
        if hasattr(config.habitat, "seed"):
            config.habitat.seed = int(evaluation_seed)
        config.habitat.dataset.split = split
        config.habitat.dataset.scenes_dir = str(habitat_data_root / "scenes")
        config.habitat.dataset.data_path = str(
            habitat_data_root
            / "datasets"
            / "vlnnav"
            / "r2r"
            / split
            / f"{split}.json.gz"
        )
    dataset = habitat.make_dataset(
        id_dataset=config.habitat.dataset.type,
        config=config.habitat.dataset,
    )
    # Env._setup_episode_iterator passes these options before the evaluator
    # takes environment.episodes modulo num_shards.  EpisodeIterator shuffles
    # and groups the shared list in place, so Dataset order alone is not enough.
    iterator_options = {
        key.lower(): value
        for key, value in config.habitat.environment.iterator_options.items()
    }
    iterator_options["seed"] = config.habitat.seed
    dataset.get_episode_iterator(**iterator_options)
    episode_ids = [str(episode.episode_id) for episode in dataset.episodes]
    if not episode_ids:
        raise RuntimeError("Habitat dataset loader returned zero episodes")
    if len(episode_ids) != len(set(episode_ids)):
        raise RuntimeError(
            "Habitat dataset episode_id is not unique; strict shard ownership "
            "cannot be audited"
        )
    return episode_ids


def _shard_from_path(path: Path, num_shards: int) -> int:
    match = SHARD_PATTERN.search(path.name)
    if match is None:
        raise RuntimeError(f"cannot infer shard from JSONL filename: {path}")
    recorded_count = int(match.group("count"))
    if recorded_count != num_shards:
        raise RuntimeError(
            f"JSONL shard count mismatch in {path}: {recorded_count} != {num_shards}"
        )
    shard = int(match.group("index"))
    if not 0 <= shard < num_shards:
        raise RuntimeError(f"invalid shard index in JSONL filename: {path}")
    return shard


def _load_partial_records(
    paths: Sequence[Path], *, num_shards: int
) -> tuple[dict[str, dict[str, Any]], dict[str, int], dict[str, int]]:
    records: dict[str, dict[str, Any]] = {}
    identity_file_shard: dict[str, int] = {}
    per_shard = Counter({str(index): 0 for index in range(num_shards)})
    for path in paths:
        file_shard = _shard_from_path(path, num_shards)
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                record = json.loads(line)
                if record.get("status") != "complete":
                    raise RuntimeError(
                        f"non-complete record in {path}:{line_number}: "
                        f"{record.get('status')!r}"
                    )
                identity = canonical_identity(record)
                if record.get("paired_identity_sha256") != identity:
                    raise RuntimeError(
                        f"paired identity digest mismatch in {path}:{line_number}"
                    )
                if identity in records:
                    raise RuntimeError(
                        f"duplicate paired identity in {path}:{line_number}"
                    )
                record_shard = int(record.get("evaluation_shard_index", -1))
                if record_shard != file_shard:
                    raise RuntimeError(
                        f"record/file shard mismatch in {path}:{line_number}: "
                        f"{record_shard} != {file_shard}"
                    )
                records[identity] = record
                identity_file_shard[identity] = file_shard
                per_shard[str(file_shard)] += 1
    if not records:
        raise RuntimeError("partial evaluation contains no complete records")
    return records, identity_file_shard, dict(per_shard)


def audit_partial_eval(
    *,
    jsonl_paths: Sequence[Path],
    dataset_json_gz: Path,
    habitat_data_root: Path | None,
    habitat_config: Path | None,
    correctnav_root: Path | None,
    split: str,
    group_label: str,
    policy_mode: str,
    model_seed: int,
    evaluation_seed: int,
    fis_ablation: str,
    num_shards: int,
    safety_margin_m: float,
    slow_interval: int,
    confidence_threshold: float,
    max_point_age: int,
) -> dict[str, Any]:
    paths = [path.resolve() for path in jsonl_paths]
    if len(paths) != len(set(paths)):
        raise RuntimeError("duplicate JSONL path supplied")
    records, file_shards, per_shard = _load_partial_records(
        paths, num_shards=num_shards
    )
    validate_evaluation_seed(
        records, expected=evaluation_seed, label=group_label
    )
    protocol = validate_evaluation_attestation(
        records,
        label=group_label,
        split=split,
        policy_mode=policy_mode,
        group_label=group_label,
        model_seed=model_seed,
        evaluation_seed=evaluation_seed,
        fis_ablation=fis_ablation,
        num_shards=num_shards,
        require_complete_shard_coverage=False,
    )
    expected_dynamic = {
        "safety_margin_m": float(safety_margin_m),
        "slow_interval": int(slow_interval),
        "confidence_threshold": float(confidence_threshold),
        "max_point_age": int(max_point_age),
    }
    dynamic_mismatch = {
        key: {"expected": expected, "recorded": protocol.get(key)}
        for key, expected in expected_dynamic.items()
        if protocol.get(key) != expected
    }
    if dynamic_mismatch:
        raise RuntimeError(f"dynamic protocol mismatch: {dynamic_mismatch}")

    habitat_order_requested = habitat_data_root is not None
    if habitat_order_requested:
        if habitat_config is None or correctnav_root is None:
            raise RuntimeError(
                "Habitat order audit requires --habitat-config and --correctnav-root"
            )
        source_episode_ids = _dataset_episode_ids_from_habitat(
            habitat_data_root=habitat_data_root,
            habitat_config=habitat_config,
            correctnav_root=correctnav_root,
            split=split,
            evaluation_seed=evaluation_seed,
        )
    else:
        source_episode_ids = _dataset_episode_ids_from_gzip(dataset_json_gz)
    source_index = {
        episode_id: index for index, episode_id in enumerate(source_episode_ids)
    }
    expected_per_shard = Counter(
        str(index % num_shards) for index in range(len(source_episode_ids))
    )
    for identity, record in records.items():
        episode_id = str(record["episode_id"])
        if episode_id not in source_index:
            raise RuntimeError("evaluation record episode is absent from source split")
        expected_shard = source_index[episode_id] % num_shards
        if expected_shard != file_shards[identity]:
            raise RuntimeError(
                "source-order shard ownership mismatch for an evaluation record"
            )

    episode_count = len(records)
    source_episode_count = len(source_episode_ids)
    if episode_count > source_episode_count:
        raise RuntimeError("partial evaluation exceeds source split episode count")
    attestation_payload = next(iter(records.values()))["evaluation_attestation"][
        "payload"
    ]
    result = {
        "schema": "nav3r-correctnav-fis-partial-eval-audit/v1",
        "status": "complete",
        "scope": "partial_resumable_eval_not_formal_result",
        "split": split,
        "group_label": group_label,
        "policy_mode": policy_mode,
        "model_seed": int(model_seed),
        "evaluation_seed": int(evaluation_seed),
        "fis_ablation": fis_ablation,
        "num_shards": int(num_shards),
        "episode_count": episode_count,
        "unique_paired_identity_count": episode_count,
        "error_count": 0,
        "source_episode_count": source_episode_count,
        "coverage_fraction": episode_count / source_episode_count,
        "observed_shards": sorted(
            int(shard) for shard, count in per_shard.items() if count
        ),
        "per_shard_episode_count": per_shard,
        "source_per_shard_episode_count": {
            str(index): int(expected_per_shard[str(index)])
            for index in range(num_shards)
        },
        "source_split_sha256": file_sha256(dataset_json_gz),
        "source_episode_order": (
            "habitat_env_dataset_order_after_episode_iterator_setup"
            if habitat_order_requested
            else "dataset_json_episodes"
        ),
        "evaluation_attestation_sha256": canonical_json_sha256(
            attestation_payload
        ),
        "protocol_validation": protocol,
        "partial_metrics_non_formal": metrics(records),
        "privacy": {
            "contains_episode_identifiers": False,
            "contains_instruction_text": False,
            "contains_trajectory_or_reference_path": False,
        },
    }
    return result


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jsonl", type=Path, action="append", required=True)
    parser.add_argument("--dataset-json-gz", type=Path, required=True)
    parser.add_argument("--habitat-data-root", type=Path)
    parser.add_argument("--habitat-config", type=Path)
    parser.add_argument("--correctnav-root", type=Path)
    parser.add_argument("--split", required=True)
    parser.add_argument("--group-label", required=True)
    parser.add_argument("--policy-mode", required=True)
    parser.add_argument("--model-seed", type=int, required=True)
    parser.add_argument("--evaluation-seed", type=int, required=True)
    parser.add_argument("--fis-ablation", default="full")
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--safety-margin-m", type=float, required=True)
    parser.add_argument("--slow-interval", type=int, required=True)
    parser.add_argument("--confidence-threshold", type=float, required=True)
    parser.add_argument("--max-point-age", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = audit_partial_eval(
        jsonl_paths=args.jsonl,
        dataset_json_gz=args.dataset_json_gz,
        habitat_data_root=args.habitat_data_root,
        habitat_config=args.habitat_config,
        correctnav_root=args.correctnav_root,
        split=args.split,
        group_label=args.group_label,
        policy_mode=args.policy_mode,
        model_seed=args.model_seed,
        evaluation_seed=args.evaluation_seed,
        fis_ablation=args.fis_ablation,
        num_shards=args.num_shards,
        safety_margin_m=args.safety_margin_m,
        slow_interval=args.slow_interval,
        confidence_threshold=args.confidence_threshold,
        max_point_age=args.max_point_age,
    )
    _atomic_write_json(args.output, payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
