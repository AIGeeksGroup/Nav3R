#!/usr/bin/env python3
"""Select FIS scheduler/gate/flywheel settings using val_seen only."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.summarize_correctnav_fis_multiseed import (
    METRICS,
    load_records,
    metrics,
    validate_evaluation_attestation,
    validate_evaluation_seed,
)
from scripts.select_correctnav_fis_gate_val_seen import (
    validate_gate_selection_ranking,
    validate_gate_selection_source_replay,
)

SEEDS = (42, 123, 777)
SELECTION_RULE = (
    "lexicographic arithmetic-mean G3: maximize SR, maximize SPL, "
    "minimize NE, maximize nDTW, minimize collision-per-step"
)
MEAN_KEYS = ("sr", "spl", "ne", "os", "ndtw", "sdtw", "collision_per_step_rate")
PLAN_SCHEMA = "nav3r-correctnav-fis-preregistered-val-seen-candidates/v1"


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def selection_score(mean_g3: dict[str, Any]) -> list[float]:
    return [
        float(mean_g3["sr"]),
        float(mean_g3["spl"]),
        -float(mean_g3["ne"]),
        float(mean_g3["ndtw"]),
        -float(mean_g3["collision_per_step_rate"]),
    ]


def validate_selection_ranking(payload: dict[str, Any]) -> dict[str, Any]:
    if (
        payload.get("schema")
        != "nav3r-correctnav-fis-val-seen-selection/v1"
        or payload.get("selection_rule") != SELECTION_RULE
        or payload.get("selection_kind") not in {"scheduler", "flywheel_round"}
    ):
        raise RuntimeError("val_seen selection ranking contract is invalid")
    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise RuntimeError("val_seen selection has no candidates")
    names = [str(candidate.get("name", "")) for candidate in candidates]
    if "" in names or len(set(names)) != len(names):
        raise RuntimeError("val_seen selection candidate names are invalid")
    for candidate in candidates:
        per_seed = candidate.get("per_seed", {})
        if set(per_seed) != {"42", "123", "777"}:
            raise RuntimeError("val_seen candidate does not contain three seeds")
        recomputed_mean = {
            key: float(
                np.mean(
                    [float(per_seed[str(seed)]["g3"][key]) for seed in SEEDS]
                )
            )
            for key in MEAN_KEYS
        }
        recorded_mean = candidate.get("arithmetic_mean_g3", {})
        if set(recorded_mean) != set(MEAN_KEYS) or any(
            not math.isclose(
                float(recorded_mean[key]), recomputed_mean[key],
                rel_tol=0.0, abs_tol=1.0e-12,
            )
            for key in MEAN_KEYS
        ):
            raise RuntimeError("val_seen candidate arithmetic mean drifted")
        score = selection_score(recomputed_mean)
        recorded_score = candidate.get("selection_score")
        if (
            not isinstance(recorded_score, list)
            or len(recorded_score) != len(score)
            or any(
                not math.isclose(float(left), right, rel_tol=0.0, abs_tol=1.0e-12)
                for left, right in zip(recorded_score, score)
            )
        ):
            raise RuntimeError("val_seen candidate selection score drifted")
    expected = max(candidates, key=lambda row: tuple(row["selection_score"]))
    if payload.get("selected_candidate") != expected:
        raise RuntimeError("val_seen selected candidate is not the ranking maximum")
    evidence = {
        "status": "passed",
        "selection_kind": payload["selection_kind"],
        "candidate_count": len(candidates),
        "selected_candidate_name": expected["name"],
        "selected_score": expected["selection_score"],
    }
    if payload["selection_kind"] == "flywheel_round":
        by_round = {int(row.get("flywheel_round", -1)): row for row in candidates}
        if set(by_round) != {0, 1} or len(candidates) != 2:
            raise RuntimeError("flywheel selection must compare exactly round0 and round1")
        selected_round = int(expected["flywheel_round"])
        recorded = payload.get("flywheel_stop_evidence", {})
        expected_stop = {
            "round0_candidate": by_round[0]["name"],
            "round0_score": by_round[0]["selection_score"],
            "round1_candidate": by_round[1]["name"],
            "round1_score": by_round[1]["selection_score"],
            "selected_round": selected_round,
            "round1_selected_on_val_seen": selected_round == 1,
            "stop_flywheel_after_round1": selected_round == 0,
            "val_unseen_consulted": False,
        }
        if recorded != expected_stop:
            raise RuntimeError("flywheel val_seen stop evidence is inconsistent")
        evidence["flywheel_stop_evidence"] = expected_stop
    return evidence


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def load_group(paths: list[str], expected_episodes: int) -> dict[str, dict[str, Any]]:
    records = load_records([Path(value) for value in paths], require_video=False)
    if len(records) != expected_episodes:
        raise RuntimeError(
            f"val_seen candidate has {len(records)} episodes, expected {expected_episodes}"
        )
    return records


def jsonl_evidence(paths: list[str]) -> list[dict[str, Any]]:
    return [
        {
            "path": str(Path(value).resolve()),
            "sha256": file_sha(Path(value)),
            "bytes": Path(value).stat().st_size,
        }
        for value in paths
    ]


def _metrics_match(left: dict[str, Any], right: dict[str, Any]) -> bool:
    if set(left) != set(METRICS) or set(right) != set(METRICS):
        return False
    for key in METRICS:
        if left[key] is None or right[key] is None:
            if left[key] is not None or right[key] is not None:
                return False
        elif not math.isclose(
            float(left[key]), float(right[key]), rel_tol=0.0, abs_tol=1.0e-12
        ):
            return False
    return True


def _verified_file_record(record: Any, label: str) -> tuple[Path, dict[str, Any]]:
    if not isinstance(record, dict):
        raise RuntimeError(f"{label} record is missing")
    path = Path(str(record.get("path", ""))).resolve()
    if not path.is_file() or file_sha(path) != record.get("sha256"):
        raise RuntimeError(f"{label} changed")
    return path, json.loads(path.read_text(encoding="utf-8"))


def _validate_selection_provenance(
    specification: dict[str, Any], payload: dict[str, Any]
) -> str:
    plan_path, plan = _verified_file_record(
        specification.get("preregistered_plan"), "preregistered candidate plan"
    )
    if (
        plan.get("schema") != PLAN_SCHEMA
        or plan.get("selection_split") != "val_seen"
        or plan.get("val_unseen_loaded") is not False
        or list(plan.get("seeds", [])) != list(SEEDS)
        or int(plan.get("fixed_protocol", {}).get("evaluation_seed", -1))
        != int(payload["evaluation_seed"])
    ):
        raise RuntimeError("preregistered candidate plan is invalid")
    if payload["selection_kind"] == "scheduler":
        gate_path, gate = _verified_file_record(
            specification.get("gate_selection"), "scheduler gate selection"
        )
        if (
            gate.get("schema")
            != "nav3r-correctnav-fis-val-seen-gate-selection/v1"
            or gate.get("status") != "complete"
            or gate.get("selection_split") != "val_seen"
            or gate.get("val_unseen_loaded") is not False
            or gate.get("selection_ranking_audit")
            != validate_gate_selection_ranking(gate)
            or gate.get("selection_source_replay_audit")
            != validate_gate_selection_source_replay(
                gate, expected_episodes=int(gate["expected_episodes"])
            )
        ):
            raise RuntimeError("scheduler gate selection is invalid")
        selected_gate = gate["selected_candidate"]
        common = specification.get("common", {})
        if (
            common.get("g1") != selected_gate.get("g1")
            or common.get("g1_group_label")
            != f"G1_{selected_gate.get('name')}"
        ):
            raise RuntimeError("scheduler G1 differs from the selected gate")
        planned = plan.get("scheduler_candidates", [])
        candidates = specification.get("candidates", [])
        if len(candidates) != len(planned):
            raise RuntimeError("scheduler candidate count differs from preregistration")
        for actual, candidate in zip(candidates, planned):
            expected_name = f"sft_{candidate['name']}"
            expected_groups = {
                "g2": f"G2_sft_{candidate['name']}",
                "g3": f"G3_sft_{candidate['name']}",
            }
            expected_settings = {
                **plan["fixed_protocol"],
                **candidate,
                "safety_margin_m": float(selected_gate["safety_margin_m"]),
            }
            if (
                actual.get("name") != expected_name
                or actual.get("group_labels") != expected_groups
                or actual.get("settings") != expected_settings
                or int(actual.get("flywheel_round", -1)) != 0
            ):
                raise RuntimeError("scheduler candidates differ from preregistration")
        return hashlib.sha256(
            f"{file_sha(plan_path)}:{file_sha(gate_path)}".encode("ascii")
        ).hexdigest()
    flywheel = plan.get("flywheel", {})
    if (
        int(flywheel.get("maximum_rounds", -1)) != 1
        or flywheel.get("train_only") is not True
        or flywheel.get("stop_if_round1_not_selected_on_val_seen") is not True
    ):
        raise RuntimeError("flywheel preregistration changed")
    initial_path, initial = _verified_file_record(
        specification.get("initial_selection"), "initial scheduler selection"
    )
    initial_ranking = validate_selection_ranking(initial)
    initial_replay = validate_selection_source_replay(
        initial, expected_episodes=int(initial["expected_episodes"])
    )
    if (
        initial.get("schema") != "nav3r-correctnav-fis-val-seen-selection/v1"
        or initial.get("selection_kind") != "scheduler"
        or initial.get("status") != "complete"
        or initial.get("selection_ranking_audit") != initial_ranking
        or initial.get("selection_source_replay_audit") != initial_replay
    ):
        raise RuntimeError("initial scheduler selection is invalid")
    candidates = specification.get("candidates", [])
    if len(candidates) != 2:
        raise RuntimeError("flywheel must compare exactly two candidates")
    selected = initial["selected_candidate"]
    round0 = candidates[0]
    if round0.get("name") != f"round0_{selected['name']}":
        raise RuntimeError("flywheel round0 name differs from initial selection")
    for key in ("group_labels", "settings", "checkpoints", "seeds"):
        if round0.get(key) != selected.get(key):
            raise RuntimeError("flywheel round0 differs from initial selection")
    initial_spec_path, initial_spec = _verified_file_record(
        initial.get("source_specification"), "initial scheduler source specification"
    )
    if specification.get("common") != initial_spec.get("common"):
        raise RuntimeError("flywheel common G0/G1 differs from initial selection")
    round1 = candidates[1]
    if (
        round1.get("name") != "round1_train_only_flywheel"
        or round1.get("group_labels")
        != {"g2": "G2_flywheel1", "g3": "G3_flywheel1"}
        or round1.get("settings") != selected.get("settings")
    ):
        raise RuntimeError("flywheel round1 violates preregistration")
    rounds = [int(candidate.get("flywheel_round", -1)) for candidate in candidates]
    if rounds != [0, 1]:
        raise RuntimeError("flywheel candidates are not exactly round0 and round1")
    return hashlib.sha256(
        (
            f"{file_sha(plan_path)}:{file_sha(initial_path)}:"
            f"{file_sha(initial_spec_path)}"
        ).encode("ascii")
    ).hexdigest()


def _verify_jsonl_evidence(
    paths: list[str], evidence: list[dict[str, Any]]
) -> None:
    if len(paths) != len(evidence):
        raise RuntimeError("val_seen source JSONL evidence count changed")
    for value, record in zip(paths, evidence):
        path = Path(value).resolve()
        if (
            str(path) != record.get("path")
            or not path.is_file()
            or path.stat().st_size != int(record.get("bytes", -1))
            or file_sha(path) != record.get("sha256")
        ):
            raise RuntimeError(f"val_seen source JSONL evidence changed: {path}")


def validate_selection_source_replay(
    payload: dict[str, Any], *, expected_episodes: int
) -> dict[str, Any]:
    if (
        int(payload.get("expected_episodes", -1)) != expected_episodes
        or payload.get("selection_split") != "val_seen"
        or payload.get("val_unseen_loaded") is not False
    ):
        raise RuntimeError("val_seen selection replay contract is invalid")
    evaluation_seed = int(payload["evaluation_seed"])
    num_shards = int(payload["num_shards"])
    common_evidence = payload.get("common_source_jsonl", {})
    if set(common_evidence) != {"g0", "g1"}:
        raise RuntimeError("val_seen common source JSONL evidence is missing")
    source = payload.get("source_specification", {})
    source_path = Path(str(source.get("path", ""))).resolve()
    if (
        not source_path.is_file()
        or file_sha(source_path) != source.get("sha256")
    ):
        raise RuntimeError("val_seen source specification changed")
    specification = json.loads(source_path.read_text(encoding="utf-8"))
    if (
        specification.get("schema")
        != "nav3r-correctnav-fis-val-seen-candidate-specification/v1"
        or specification.get("kind") != payload.get("selection_kind")
        or int(specification.get("evaluation_seed", -1)) != evaluation_seed
        or int(specification.get("num_shards", -1)) != num_shards
        or specification.get("split") != "val_seen"
        or specification.get("val_unseen_loaded") is not False
    ):
        raise RuntimeError("replayed val_seen source specification is invalid")
    provenance_sha256 = _validate_selection_provenance(specification, payload)
    common_spec = specification["common"]
    common_records = {}
    for group in ("g0", "g1"):
        paths = common_spec[group]
        _verify_jsonl_evidence(paths, common_evidence[group])
        common_records[group] = load_group(paths, expected_episodes)
    reference = set(common_records["g0"])
    if set(common_records["g1"]) != reference:
        raise RuntimeError("replayed val_seen G0/G1 identities are not paired")
    common_expected = {
        "g0": ("single1", "G0"),
        "g1": ("single1_zplusm", str(common_spec["g1_group_label"])),
    }
    for group, (mode, label) in common_expected.items():
        replayed = validate_evaluation_attestation(
            common_records[group], label=f"replayed val_seen {group.upper()}",
            split="val_seen", policy_mode=mode, group_label=label,
            model_seed=42, evaluation_seed=evaluation_seed,
            fis_ablation="full", num_shards=num_shards,
        )
        if replayed != payload["common_evaluation_protocol_audits"][group]:
            raise RuntimeError(f"replayed val_seen {group} protocol audit drifted")
    source_candidates = {
        str(candidate["name"]): candidate
        for candidate in specification["candidates"]
    }
    if set(source_candidates) != {
        str(candidate["name"]) for candidate in payload["candidates"]
    }:
        raise RuntimeError("replayed val_seen candidate set changed")
    for candidate in payload["candidates"]:
        original = source_candidates[str(candidate["name"])]
        for key in (
            "settings", "group_labels", "checkpoints", "seeds",
            "flywheel_round",
        ):
            if candidate.get(key) != original.get(key):
                raise RuntimeError(
                    f"replayed val_seen candidate definition changed: {key}"
                )
        source_jsonl = candidate.get("source_jsonl", {})
        if set(source_jsonl) != {"42", "123", "777"}:
            raise RuntimeError("candidate source JSONL evidence lacks three seeds")
        for seed in SEEDS:
            seed_key = str(seed)
            if set(source_jsonl[seed_key]) != {"g2", "g3"}:
                raise RuntimeError("candidate source JSONL evidence lacks G2/G3")
            for group, mode in (
                ("g2", "fis_single1"),
                ("g3", "fis_single1_zplusm"),
            ):
                paths = candidate["seeds"][seed_key][group]
                _verify_jsonl_evidence(paths, source_jsonl[seed_key][group])
                records = load_group(paths, expected_episodes)
                if set(records) != reference:
                    raise RuntimeError("replayed val_seen candidate is not paired")
                replayed_metrics = metrics(records)
                if not _metrics_match(
                    replayed_metrics, candidate["per_seed"][seed_key][group]
                ):
                    raise RuntimeError("replayed val_seen candidate metrics drifted")
                replayed_audit = validate_evaluation_attestation(
                    records,
                    label=(
                        f"replayed {candidate['name']} seed{seed} {group.upper()}"
                    ),
                    split="val_seen", policy_mode=mode,
                    group_label=str(candidate["group_labels"][group]),
                    model_seed=seed, evaluation_seed=evaluation_seed,
                    fis_ablation="full", num_shards=num_shards,
                )
                if replayed_audit != candidate[
                    "evaluation_protocol_audits"
                ][seed_key][group]:
                    raise RuntimeError("replayed candidate protocol audit drifted")
    ranking = validate_selection_ranking(payload)
    return {
        "status": "passed",
        "selection_kind": payload["selection_kind"],
        "candidate_count": ranking["candidate_count"],
        "episode_count": expected_episodes,
        "logical_shards": num_shards,
        "source_jsonl_file_count": 2 * num_shards + len(SEEDS) * 2 * num_shards * len(payload["candidates"]),
        "selected_candidate_name": ranking["selected_candidate_name"],
        "selection_provenance_sha256": provenance_sha256,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates-json", type=Path, required=True)
    parser.add_argument("--expected-episodes", type=int, default=778)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    specification = json.loads(args.candidates_json.read_text(encoding="utf-8"))
    if specification.get("split") != "val_seen":
        raise RuntimeError("selection specification is not val_seen")
    if specification.get("val_unseen_loaded") is not False:
        raise RuntimeError("selection specification does not forbid val_unseen")
    evaluation_seed = int(specification["evaluation_seed"])
    num_shards = int(specification["num_shards"])
    common = specification["common"]
    g0 = load_group(common["g0"], args.expected_episodes)
    g1 = load_group(common["g1"], args.expected_episodes)
    reference = set(g0)
    if set(g1) != reference:
        raise RuntimeError("val_seen G0/G1 identities are not paired")
    validate_evaluation_seed(g0, expected=evaluation_seed, label="val_seen G0")
    validate_evaluation_seed(g1, expected=evaluation_seed, label="val_seen G1")
    common_protocol_audits = {
        "g0": validate_evaluation_attestation(
            g0, label="val_seen G0", split="val_seen", policy_mode="single1",
            group_label="G0", model_seed=42, evaluation_seed=evaluation_seed,
            fis_ablation="full", num_shards=num_shards,
        ),
        "g1": validate_evaluation_attestation(
            g1, label="val_seen G1", split="val_seen",
            policy_mode="single1_zplusm",
            group_label=str(common["g1_group_label"]), model_seed=42,
            evaluation_seed=evaluation_seed, fis_ablation="full",
            num_shards=num_shards,
        ),
    }

    rows = []
    for candidate in specification["candidates"]:
        seed_metrics: dict[int, dict[str, Any]] = {}
        seed_protocol_audits: dict[int, dict[str, Any]] = {}
        group_labels = candidate["group_labels"]
        for seed in SEEDS:
            seed_spec = candidate["seeds"][str(seed)]
            g2 = load_group(seed_spec["g2"], args.expected_episodes)
            g3 = load_group(seed_spec["g3"], args.expected_episodes)
            if set(g2) != reference or set(g3) != reference:
                raise RuntimeError(
                    f"candidate {candidate['name']} seed{seed} is not strictly paired"
                )
            validate_evaluation_seed(
                g2,
                expected=evaluation_seed,
                label=f"candidate {candidate['name']} seed{seed} G2",
            )
            validate_evaluation_seed(
                g3,
                expected=evaluation_seed,
                label=f"candidate {candidate['name']} seed{seed} G3",
            )
            seed_metrics[seed] = {"g2": metrics(g2), "g3": metrics(g3)}
            seed_protocol_audits[seed] = {
                "g2": validate_evaluation_attestation(
                    g2, label=f"candidate {candidate['name']} seed{seed} G2",
                    split="val_seen", policy_mode="fis_single1",
                    group_label=str(group_labels["g2"]), model_seed=seed,
                    evaluation_seed=evaluation_seed, fis_ablation="full",
                    num_shards=num_shards,
                ),
                "g3": validate_evaluation_attestation(
                    g3, label=f"candidate {candidate['name']} seed{seed} G3",
                    split="val_seen", policy_mode="fis_single1_zplusm",
                    group_label=str(group_labels["g3"]), model_seed=seed,
                    evaluation_seed=evaluation_seed, fis_ablation="full",
                    num_shards=num_shards,
                ),
            }
        mean_g3 = {
            key: float(np.mean([seed_metrics[seed]["g3"][key] for seed in SEEDS]))
            for key in ("sr", "spl", "ne", "os", "ndtw", "sdtw", "collision_per_step_rate")
        }
        score = selection_score(mean_g3)
        rows.append(
            {
                "name": candidate["name"],
                "settings": candidate["settings"],
                "group_labels": group_labels,
                "checkpoints": candidate["checkpoints"],
                "seeds": candidate["seeds"],
                "flywheel_round": candidate.get("flywheel_round", 0),
                "per_seed": seed_metrics,
                "source_jsonl": {
                    str(seed): {
                        group: jsonl_evidence(candidate["seeds"][str(seed)][group])
                        for group in ("g2", "g3")
                    }
                    for seed in SEEDS
                },
                "evaluation_protocol_audits": seed_protocol_audits,
                "arithmetic_mean_g3": mean_g3,
                "selection_score": score,
            }
        )
    if not rows:
        raise RuntimeError("selection specification contains no candidates")
    selected = max(rows, key=lambda row: tuple(row["selection_score"]))
    selection_kind = str(specification.get("kind", ""))
    payload = {
        "schema": "nav3r-correctnav-fis-val-seen-selection/v1",
        "status": "complete",
        "selection_split": "val_seen",
        "val_unseen_loaded": False,
        "evaluation_seed": evaluation_seed,
        "expected_episodes": args.expected_episodes,
        "strictly_paired": True,
        "num_shards": num_shards,
        "common_evaluation_protocol_audits": common_protocol_audits,
        "common_source_jsonl": {
            "g0": jsonl_evidence(common["g0"]),
            "g1": jsonl_evidence(common["g1"]),
        },
        "selection_kind": selection_kind,
        "selection_rule": SELECTION_RULE,
        "selected_candidate": selected,
        "candidates": rows,
        "source_specification": {
            "path": str(args.candidates_json.resolve()),
            "sha256": file_sha(args.candidates_json),
        },
    }
    if selection_kind == "flywheel_round":
        by_round = {int(row["flywheel_round"]): row for row in rows}
        selected_round = int(selected["flywheel_round"])
        payload["flywheel_stop_evidence"] = {
            "round0_candidate": by_round[0]["name"],
            "round0_score": by_round[0]["selection_score"],
            "round1_candidate": by_round[1]["name"],
            "round1_score": by_round[1]["selection_score"],
            "selected_round": selected_round,
            "round1_selected_on_val_seen": selected_round == 1,
            "stop_flywheel_after_round1": selected_round == 0,
            "val_unseen_consulted": False,
        }
    payload["selection_ranking_audit"] = validate_selection_ranking(payload)
    payload["selection_source_replay_audit"] = validate_selection_source_replay(
        payload, expected_episodes=args.expected_episodes
    )
    atomic_json(args.output, payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
