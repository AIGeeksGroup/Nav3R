#!/usr/bin/env python3
"""Mix train-only flywheel corrections with the immutable oracle train index."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--oracle-index", type=Path, required=True)
    parser.add_argument("--correction-jsonl", type=Path, action="append", required=True)
    parser.add_argument("--correction-repeat", type=int, default=8)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--manifest-json", type=Path, required=True)
    args = parser.parse_args()
    if args.correction_repeat < 1:
        raise ValueError("correction-repeat must be positive")
    oracle = load(args.oracle_index)
    corrections = [
        record
        for path in args.correction_jsonl
        for record in load(path)
    ]
    if not oracle or not corrections:
        raise RuntimeError("oracle and correction indices must both be nonempty")
    for record in [*oracle, *corrections]:
        if record.get("split") != "train":
            raise RuntimeError("flywheel index may contain train samples only")
        if not record.get("allowed_uses", {}).get("gradient_update", False):
            raise RuntimeError("flywheel index contains a sample unauthorized for gradients")
        if record.get("future_frame_leakage") is not False:
            raise RuntimeError("flywheel index contains a sample without a no-future proof")
    correction_identities = [str(record["sample_identity"]) for record in corrections]
    if len(set(correction_identities)) != len(correction_identities):
        raise RuntimeError("correction indices contain duplicate sample identities")
    for record in corrections:
        if record.get("wrong_action_positive_supervision") is not False:
            raise RuntimeError("flywheel correction positively supervises a wrong action")
        if record.get("correction_future_frames_used_as_action_input") is not False:
            raise RuntimeError("flywheel correction leaks post-correction frames into action input")
    identities = {str(record["sample_identity"]) for record in oracle}
    if len(identities) != len(oracle):
        raise RuntimeError("oracle index contains duplicate identities")
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output_jsonl.with_suffix(args.output_jsonl.suffix + ".tmp")
    written = 0
    with temporary.open("w", encoding="utf-8") as handle:
        for record in oracle:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
            written += 1
        for repeat in range(args.correction_repeat):
            for source in corrections:
                record = dict(source)
                identity = hashlib.sha256(
                    f"{source['sample_identity']}:flywheel-repeat:{repeat}".encode()
                ).hexdigest()
                if identity in identities:
                    raise RuntimeError(f"duplicate mixed sample identity: {identity}")
                identities.add(identity)
                record["sample_identity"] = identity
                record["flywheel_source_sample_identity"] = source["sample_identity"]
                record["flywheel_repeat_index"] = repeat
                handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
                written += 1
    os.replace(temporary, args.output_jsonl)
    atomic_json(
        args.manifest_json,
        {
            "schema": "nav3r-correctnav-fis-flywheel-training-index/v1",
            "status": "complete",
            "split": "train",
            "val_seen_loaded": False,
            "val_unseen_loaded": False,
            "oracle_index": str(args.oracle_index.resolve()),
            "oracle_index_sha256": file_sha(args.oracle_index),
            "oracle_samples": len(oracle),
            "correction_sources": [
                {"path": str(path.resolve()), "sha256": file_sha(path)}
                for path in args.correction_jsonl
            ],
            "unique_correction_samples": len(corrections),
            "correction_repeat": args.correction_repeat,
            "mixed_samples": written,
            "unique_sample_identities": len(identities),
            "output_jsonl": str(args.output_jsonl.resolve()),
            "output_jsonl_sha256": file_sha(args.output_jsonl),
            "future_frame_leakage": False,
            "wrong_action_positive_supervision": False,
        },
    )


if __name__ == "__main__":
    main()
