#!/usr/bin/env python3
"""Aggregate the preregistered expanded confirmatory4 offline evaluation."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
from statistics import mean


SEEDS = (42, 123, 777)
EXPECTED_SOURCE_SHA = {
    "training_source_sha256": "7d7df8aaf84c8f8599bea01911fd759745906fb8d0c7f594af782cff1b91b9ff",
    "bridge_source_sha256": "85da4b42b10b332b2f9314d672db72480d43eb6689e50f2548552ade3583f1b9",
    "token_encoder_source_sha256": "a06f756d697dc7c73d5069357556a2d0995de6b387d2103e900a87d825fc340e",
    "mtu3d_query3d_source_sha256": "d9c315a54b092da96e74279c46e331ca02c6cac6891c06c4b2f962637a49ac99",
}
EXPECTED_ADAPTER_SHA = {
    42: "5e1f360483acff9b43d4e42ab28faea5b133c4965acc42646912312e101c713b",
    123: "1cc590fc4280a81b265ddada7831a89f29a72233b849d3a03906a0189110a94e",
    777: "5c620c3e4722b148f474642a71b7c04f7e0d9de415acc436f6f1f91f8eb89de3",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def identity(record: dict) -> tuple:
    return (
        record["scene_id"],
        record["episode_id"],
        record["sub_episode_id"],
        record["time_step"],
    )


def clustered_ci(records: list[dict], field: str, *, seed: int, draws: int) -> dict:
    by_scene: dict[str, list[float]] = defaultdict(list)
    for record in records:
        by_scene[record["scene_id"]].append(
            float(record["fused"][field]) - float(record["baseline"][field])
        )
    scenes = sorted(by_scene)
    observed = mean(value for values in by_scene.values() for value in values)
    generator = random.Random(seed)
    samples = []
    for _ in range(draws):
        selected = [generator.choice(scenes) for _ in scenes]
        values = [value for scene in selected for value in by_scene[scene]]
        samples.append(mean(values))
    samples.sort()
    lo = samples[int(0.025 * draws)]
    hi = samples[min(draws - 1, int(0.975 * draws))]
    return {
        "estimate": observed,
        "ci95_low": lo,
        "ci95_high": hi,
        "scene_count": len(scenes),
        "resamples": draws,
    }


def clustered_ci_across_seeds(
    records_by_seed: dict[int, list[dict]],
    field: str,
    *,
    seed: int,
    draws: int,
) -> dict:
    """Bootstrap scenes while treating the three frozen seeds as replicas."""

    by_scene: dict[str, list[float]] = defaultdict(list)
    for records in records_by_seed.values():
        for record in records:
            by_scene[record["scene_id"]].append(
                float(record["fused"][field])
                - float(record["baseline"][field])
            )
    scenes = sorted(by_scene)
    observed = mean(value for values in by_scene.values() for value in values)
    generator = random.Random(seed)
    samples = []
    for _ in range(draws):
        selected = [generator.choice(scenes) for _ in scenes]
        values = [value for scene in selected for value in by_scene[scene]]
        samples.append(mean(values))
    samples.sort()
    return {
        "estimate": observed,
        "ci95_low": samples[int(0.025 * draws)],
        "ci95_high": samples[min(draws - 1, int(0.975 * draws))],
        "scene_count": len(scenes),
        "frozen_seed_count": len(records_by_seed),
        "resamples": draws,
        "bootstrap_unit": "scene_with_fixed_seed_replicates",
    }


def rescue_harm(records: list[dict], field: str) -> dict:
    rescue = sum(
        (not bool(record["baseline"][field])) and bool(record["fused"][field])
        for record in records
    )
    harm = sum(
        bool(record["baseline"][field]) and (not bool(record["fused"][field]))
        for record in records
    )
    return {
        "rescue": rescue,
        "harm": harm,
        "net": rescue - harm,
        "unchanged": len(records) - rescue - harm,
    }


def load_result(root: Path, name: str) -> dict:
    path = root / name / "result.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-resamples", type=int, default=10000)
    args = parser.parse_args()

    prereg_path = args.root / "preregistration.json"
    prereg = json.loads(prereg_path.read_text(encoding="utf-8"))
    expected_count = (
        prereg["data"]["scene_count"] * prereg["data"]["decisions_per_scene"]
    )
    results = {seed: load_result(args.root, f"seed{seed}") for seed in SEEDS}
    no_point = load_result(args.root, "no_point_seed42")

    integrity = {
        "preregistration_sha256": sha256(prereg_path),
        "sample_count_exact": {},
        "scene_set_exact": {},
        "source_sha_exact": {},
        "adapter_sha_exact": {},
        "navigation_frozen": {},
        "ptv3_frozen": {},
    }
    metrics = {}
    paired = {}
    records_by_seed: dict[int, list[dict]] = {}
    expected_scenes = set(prereg["data"]["scene_ids"])
    for seed, result in results.items():
        validation = result["best_validation"]
        baseline = validation["aggregate"]["baseline"]
        fused = validation["aggregate"]["fused"]
        records = validation["records"]
        records_by_seed[seed] = records
        if len({identity(record) for record in records}) != len(records):
            raise RuntimeError(f"duplicate paired identities for seed {seed}")
        integrity["sample_count_exact"][str(seed)] = len(records) == expected_count
        integrity["scene_set_exact"][str(seed)] = {
            record["scene_id"] for record in records
        } == expected_scenes
        integrity["source_sha_exact"][str(seed)] = all(
            result["implementation"].get(key) == value
            for key, value in EXPECTED_SOURCE_SHA.items()
        )
        integrity["adapter_sha_exact"][str(seed)] = (
            result["loaded_adapter"]["sha256"] == EXPECTED_ADAPTER_SHA[seed]
        )
        integrity["navigation_frozen"][str(seed)] = bool(
            result["navigation_parameters_bitwise_unchanged"]
        )
        integrity["ptv3_frozen"][str(seed)] = bool(
            result["sonata_backbone_parameters_bitwise_unchanged"]
        )
        metrics[str(seed)] = {
            "baseline": baseline,
            "fused": fused,
            "ground_gain": fused["ground_accuracy"] - baseline["ground_accuracy"],
            "joint_gain": fused["joint_accuracy"] - baseline["joint_accuracy"],
            "ground_top5_gain": (
                fused["ground_top5_accuracy"] - baseline["ground_top5_accuracy"]
            ),
            "loss_reduction": baseline["mean_loss"] - fused["mean_loss"],
        }
        paired[str(seed)] = {
            "ground": clustered_ci(
                records,
                "ground_correct",
                seed=20260823 + seed,
                draws=args.bootstrap_resamples,
            ),
            "joint": clustered_ci(
                records,
                "joint_correct",
                seed=30260823 + seed,
                draws=args.bootstrap_resamples,
            ),
            "ground_top5": clustered_ci(
                records,
                "ground_top5_correct",
                seed=40260823 + seed,
                draws=args.bootstrap_resamples,
            ),
            "ground_rescue_harm": rescue_harm(records, "ground_correct"),
            "joint_rescue_harm": rescue_harm(records, "joint_correct"),
        }

    no_point_validation = no_point["best_validation"]
    no_point_baseline = no_point_validation["aggregate"]["baseline"]
    no_point_fused = no_point_validation["aggregate"]["fused"]
    no_point_exact = {
        key: no_point_fused[key] == no_point_baseline[key]
        for key in (
            "ground_accuracy",
            "joint_accuracy",
            "ground_top5_accuracy",
            "decision_accuracy",
        )
    }
    no_point_exact["record_predictions"] = all(
        record["fused"][prediction] == record["baseline"][prediction]
        for record in no_point_validation["records"]
        for prediction in ("ground_prediction", "decision_prediction")
    )
    integrity["no_point_source_sha_exact"] = all(
        no_point["implementation"].get(key) == value
        for key, value in EXPECTED_SOURCE_SHA.items()
    )
    integrity["no_point_adapter_sha_exact"] = (
        no_point["loaded_adapter"]["sha256"] == EXPECTED_ADAPTER_SHA[42]
    )
    integrity["no_point_sample_count_exact"] = (
        len(no_point_validation["records"]) == expected_count
    )
    integrity_passed = all(
        all(value.values()) if isinstance(value, dict) else bool(value)
        for value in integrity.values()
        if not isinstance(value, str)
    ) and all(no_point_exact.values())

    ground_gains = [metrics[str(seed)]["ground_gain"] for seed in SEEDS]
    joint_gains = [metrics[str(seed)]["joint_gain"] for seed in SEEDS]
    combined_bootstrap = {
        "ground": clustered_ci_across_seeds(
            records_by_seed,
            "ground_correct",
            seed=50260823,
            draws=args.bootstrap_resamples,
        ),
        "joint": clustered_ci_across_seeds(
            records_by_seed,
            "joint_correct",
            seed=60260823,
            draws=args.bootstrap_resamples,
        ),
        "ground_top5": clustered_ci_across_seeds(
            records_by_seed,
            "ground_top5_correct",
            seed=70260823,
            draws=args.bootstrap_resamples,
        ),
    }
    per_scene_three_seed_mean = {}
    for scene in sorted(expected_scenes):
        scene_records = [
            record
            for records in records_by_seed.values()
            for record in records
            if record["scene_id"] == scene
        ]
        per_scene_three_seed_mean[scene] = {
            "replicate_decision_count": len(scene_records),
            "ground_gain": mean(
                float(record["fused"]["ground_correct"])
                - float(record["baseline"]["ground_correct"])
                for record in scene_records
            ),
            "joint_gain": mean(
                float(record["fused"]["joint_correct"])
                - float(record["baseline"]["joint_correct"])
                for record in scene_records
            ),
            "ground_top5_gain": mean(
                float(record["fused"]["ground_top5_correct"])
                - float(record["baseline"]["ground_top5_correct"])
                for record in scene_records
            ),
            "ground_rescue_harm": rescue_harm(scene_records, "ground_correct"),
            "joint_rescue_harm": rescue_harm(scene_records, "joint_correct"),
        }
    acceptance = {
        "integrity_required": integrity_passed,
        "mean_ground_gain_strictly_positive": mean(ground_gains) > 0,
        "positive_ground_gain_seeds_at_least_2": sum(v > 0 for v in ground_gains) >= 2,
        "mean_joint_gain_strictly_positive": mean(joint_gains) > 0,
        "no_point_ground_and_joint_exactly_equal_baseline": (
            no_point_exact["ground_accuracy"]
            and no_point_exact["joint_accuracy"]
            and no_point_exact["record_predictions"]
        ),
    }
    output = {
        "schema": "nav3r-offline-confirmatory4-expanded16-analysis/v1",
        "status": "passed" if all(acceptance.values()) else "failed",
        "claim_scope": "offline_heldout_ovon_grounding_and_decision_only",
        "preregistration": str(prereg_path),
        "expected_decisions_per_seed": expected_count,
        "integrity": integrity,
        "integrity_passed": integrity_passed,
        "per_seed": metrics,
        "paired_scene_cluster_bootstrap": paired,
        "three_seed_scene_cluster_bootstrap": combined_bootstrap,
        "per_scene_three_seed_mean": per_scene_three_seed_mean,
        "three_seed_replicate_rescue_harm": {
            "ground": rescue_harm(
                [record for records in records_by_seed.values() for record in records],
                "ground_correct",
            ),
            "joint": rescue_harm(
                [record for records in records_by_seed.values() for record in records],
                "joint_correct",
            ),
        },
        "three_seed_mean": {
            "baseline_ground_accuracy": mean(
                metrics[str(seed)]["baseline"]["ground_accuracy"] for seed in SEEDS
            ),
            "fused_ground_accuracy": mean(
                metrics[str(seed)]["fused"]["ground_accuracy"] for seed in SEEDS
            ),
            "ground_gain": mean(ground_gains),
            "baseline_joint_accuracy": mean(
                metrics[str(seed)]["baseline"]["joint_accuracy"] for seed in SEEDS
            ),
            "fused_joint_accuracy": mean(
                metrics[str(seed)]["fused"]["joint_accuracy"] for seed in SEEDS
            ),
            "joint_gain": mean(joint_gains),
            "baseline_ground_top5_accuracy": mean(
                metrics[str(seed)]["baseline"]["ground_top5_accuracy"] for seed in SEEDS
            ),
            "fused_ground_top5_accuracy": mean(
                metrics[str(seed)]["fused"]["ground_top5_accuracy"] for seed in SEEDS
            ),
            "ground_top5_gain": mean(
                metrics[str(seed)]["ground_top5_gain"] for seed in SEEDS
            ),
            "loss_reduction": mean(
                metrics[str(seed)]["loss_reduction"] for seed in SEEDS
            ),
        },
        "no_point_seed42": {
            "baseline": no_point_baseline,
            "fused": no_point_fused,
            "exact": no_point_exact,
            "loss_decomposition": {
                "baseline_to_no_point_reduction_from_loaded_calibration_or_non_point_terms": (
                    no_point_baseline["mean_loss"] - no_point_fused["mean_loss"]
                ),
                "no_point_to_full_seed42_incremental_point_reduction": (
                    no_point_fused["mean_loss"]
                    - metrics["42"]["fused"]["mean_loss"]
                ),
                "total_baseline_to_full_seed42_reduction": (
                    no_point_baseline["mean_loss"]
                    - metrics["42"]["fused"]["mean_loss"]
                ),
                "interpretation": (
                    "Only no_point_to_full is point-signal-specific; total loss "
                    "reduction must not be wholly attributed to point clouds."
                ),
            },
        },
        "acceptance": acceptance,
        "confidence_interval_policy": "reported_descriptively_not_a_hard_gate",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "status": output["status"],
        "integrity_passed": integrity_passed,
        "three_seed_mean": output["three_seed_mean"],
        "acceptance": acceptance,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()

