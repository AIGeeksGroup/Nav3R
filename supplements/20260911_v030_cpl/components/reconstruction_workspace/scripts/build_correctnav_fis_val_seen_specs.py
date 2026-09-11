#!/usr/bin/env python3
"""Build immutable val_seen-only gate, scheduler, and flywheel selection specs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

SEEDS = (42, 123, 777)


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def jsonl_paths(eval_root: Path, trial: str, expected_shards: int) -> list[str]:
    paths = sorted((eval_root / trial / "jsonl").glob("shard*of*.jsonl"))
    if len(paths) != expected_shards:
        raise RuntimeError(
            f"trial {trial} has {len(paths)}/{expected_shards} JSONL shards"
        )
    return [str(path.resolve()) for path in paths]


def checkpoint_paths(trial_root: Path, trial: str) -> dict[str, str]:
    best = trial_root / trial / "best"
    paths = {
        "lora": best / "lora",
        "fis_adapter": best / "fis_adapter.pt",
        "rgb_projector": best / "rgb_projector.pt",
    }
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"checkpoint is incomplete: {missing}")
    return {name: str(path.resolve()) for name, path in paths.items()}


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=("gate", "scheduler", "flywheel"), required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument("--trial-root", type=Path, required=True)
    parser.add_argument("--expected-shards", type=int, default=6)
    parser.add_argument("--gate-selection", type=Path)
    parser.add_argument("--initial-selection", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    if (
        plan.get("selection_split") != "val_seen"
        or plan.get("val_unseen_loaded") is not False
    ):
        raise RuntimeError("candidate plan is not val_seen-only")

    common = {
        "schema": "nav3r-correctnav-fis-val-seen-candidate-specification/v1",
        "split": "val_seen",
        "val_unseen_loaded": False,
        "evaluation_seed": int(plan["fixed_protocol"]["evaluation_seed"]),
        "num_shards": int(args.expected_shards),
        "preregistered_plan": {
            "path": str(args.plan.resolve()),
            "sha256": file_sha(args.plan),
        },
    }
    g0 = jsonl_paths(args.eval_root, "val_seen_G0_seed42", args.expected_shards)
    if args.kind == "gate":
        payload = {
            **common,
            "kind": "geometry_gate",
            "g0": g0,
            "candidates": [
                {
                    "name": candidate["name"],
                    "safety_margin_m": candidate["safety_margin_m"],
                    "g1": jsonl_paths(
                        args.eval_root,
                        f"val_seen_{candidate['name']}_G1_seed42",
                        args.expected_shards,
                    ),
                }
                for candidate in plan["gate_candidates"]
            ],
        }
    elif args.kind == "scheduler":
        if args.gate_selection is None:
            raise RuntimeError("scheduler spec requires --gate-selection")
        gate = json.loads(args.gate_selection.read_text(encoding="utf-8"))
        if gate.get("selection_split") != "val_seen" or gate.get("val_unseen_loaded") is not False:
            raise RuntimeError("gate selection is not val_seen-only")
        safety_margin = float(gate["selected_candidate"]["safety_margin_m"])
        g1 = [str(Path(path).resolve()) for path in gate["selected_candidate"]["g1"]]
        candidates = []
        for candidate in plan["scheduler_candidates"]:
            seeds: dict[str, Any] = {}
            checkpoints: dict[str, Any] = {}
            for seed in SEEDS:
                seeds[str(seed)] = {
                    "g2": jsonl_paths(
                        args.eval_root,
                        f"val_seen_sft_{candidate['name']}_G2_seed{seed}",
                        args.expected_shards,
                    ),
                    "g3": jsonl_paths(
                        args.eval_root,
                        f"val_seen_sft_{candidate['name']}_G3_seed{seed}",
                        args.expected_shards,
                    ),
                }
                checkpoints[str(seed)] = checkpoint_paths(
                    args.trial_root, f"correctnav_fis_lora_sft_seed{seed}_v1"
                )
            candidates.append(
                {
                    "name": f"sft_{candidate['name']}",
                    "group_labels": {
                        "g2": f"G2_sft_{candidate['name']}",
                        "g3": f"G3_sft_{candidate['name']}",
                    },
                    "settings": {
                        **plan["fixed_protocol"],
                        **candidate,
                        "safety_margin_m": safety_margin,
                    },
                    "checkpoints": checkpoints,
                    "seeds": seeds,
                    "flywheel_round": 0,
                }
            )
        payload = {
            **common,
            "kind": "scheduler",
            "common": {
                "g0": g0,
                "g1": g1,
                "g1_group_label": f"G1_{gate['selected_candidate']['name']}",
            },
            "candidates": candidates,
            "gate_selection": {
                "path": str(args.gate_selection.resolve()),
                "sha256": file_sha(args.gate_selection),
            },
        }
    else:
        if args.initial_selection is None:
            raise RuntimeError("flywheel spec requires --initial-selection")
        initial = json.loads(args.initial_selection.read_text(encoding="utf-8"))
        if initial.get("selection_split") != "val_seen" or initial.get("val_unseen_loaded") is not False:
            raise RuntimeError("initial scheduler selection is not val_seen-only")
        selected = initial["selected_candidate"]
        flywheel_seeds: dict[str, Any] = {}
        flywheel_checkpoints: dict[str, Any] = {}
        for seed in SEEDS:
            flywheel_seeds[str(seed)] = {
                "g2": jsonl_paths(
                    args.eval_root,
                    f"val_seen_flywheel1_G2_seed{seed}",
                    args.expected_shards,
                ),
                "g3": jsonl_paths(
                    args.eval_root,
                    f"val_seen_flywheel1_G3_seed{seed}",
                    args.expected_shards,
                ),
            }
            flywheel_checkpoints[str(seed)] = checkpoint_paths(
                args.trial_root,
                f"correctnav_fis_flywheel_sft_seed{seed}_round1",
            )
        initial_candidate = {
            "name": f"round0_{selected['name']}",
            "group_labels": selected["group_labels"],
            "settings": selected["settings"],
            "checkpoints": selected["checkpoints"],
            "seeds": selected["seeds"],
            "flywheel_round": 0,
        }
        flywheel_candidate = {
            "name": "round1_train_only_flywheel",
            "group_labels": {
                "g2": "G2_flywheel1",
                "g3": "G3_flywheel1",
            },
            "settings": selected["settings"],
            "checkpoints": flywheel_checkpoints,
            "seeds": flywheel_seeds,
            "flywheel_round": 1,
        }
        payload = {
            **common,
            "kind": "flywheel_round",
            "common": {
                "g0": [str(Path(path).resolve()) for path in selected["seeds"]["42"].get("g0", g0)],
                "g1": json.loads(args.gate_selection.read_text(encoding="utf-8"))["selected_candidate"]["g1"]
                if args.gate_selection is not None
                else g0,
                "g1_group_label": (
                    f"G1_{json.loads(args.gate_selection.read_text(encoding='utf-8'))['selected_candidate']['name']}"
                    if args.gate_selection is not None
                    else "G0"
                ),
            },
            "candidates": [initial_candidate, flywheel_candidate],
            "initial_selection": {
                "path": str(args.initial_selection.resolve()),
                "sha256": file_sha(args.initial_selection),
            },
        }
        # The initial selector carries G2/G3 paths per seed but G0/G1 are common.
        # Keep the original G0 and the separately selected G1 explicitly.
        payload["common"]["g0"] = g0
        if args.gate_selection is None:
            raise RuntimeError("flywheel spec requires --gate-selection")

    atomic_json(args.output, payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
