#!/usr/bin/env python3
"""Train and causally validate the stage-1 v43 PTv3 candidate ranker.

Only official HM3D train decision caches are accepted.  MTU3D is not loaded
and neither MTU3D nor PTv3 is optimized: the trainable module reads previously
audited frozen PTv3 tokens.  Scene-disjoint selection is used only for early
stopping; the formal HM3D validation split is never read here.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import random
import sys
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F


CONTROL_SEED = 2026081601
BOOTSTRAP_SAMPLES = 5000
MINIMUM_PRIMARY_PREDICTION_CHANGE_RATE = 0.10
MINIMUM_POINT_ZERO_TOP1_GAIN = 0.03
V102_MINIMUM_TYPE_ACCURACY = 0.58
CONTROL_NAMES = (
    "candidate_binding_shuffle",
    "wrong_scene_1",
    "wrong_scene_2",
    "wrong_scene_3",
    "semantic_zero",
    "coordinate_shuffle",
    "semantic_shuffle",
    "ptv3_backbone_zero",
)
PRIMARY_CONTROLS = (
    "candidate_binding_shuffle",
    "wrong_scene_1",
    "wrong_scene_2",
    "wrong_scene_3",
)


def hierarchical_causal_specificity_gate(
    conditions: Mapping[str, Mapping[str, Any]],
) -> dict[str, bool]:
    """Require hierarchical point grounding to depend on PTv3 and bindings."""

    required = (
        "correct",
        "semantic_shuffle",
        "coordinate_shuffle",
        "ptv3_backbone_zero",
    )
    missing = [name for name in required if name not in conditions]
    if missing:
        raise RuntimeError(f"hierarchical causal conditions missing: {missing}")
    correct = float(conditions["correct"]["top1_accuracy"])
    return {
        "correct_ground_gain_at_least_1pp_over_semantic_and_coordinate_shuffle": all(
            correct - float(conditions[name]["top1_accuracy"]) >= 0.01
            for name in ("semantic_shuffle", "coordinate_shuffle")
        ),
        "correct_ground_gain_at_least_3pp_over_ptv3_zero": (
            correct - float(conditions["ptv3_backbone_zero"]["top1_accuracy"])
            >= MINIMUM_POINT_ZERO_TOP1_GAIN
        ),
    }
HIERARCHICAL_RANKER_VARIANTS = frozenset(
    {
        "v66_type_hierarchical",
        "v104_goal_type_hierarchical",
        "v106_dual_type_hierarchical",
        "v107_max_type_hierarchical",
        "v140_geometric_shell_hierarchical",
    }
)


def checkpoint_selection_key(
    correct_condition: Mapping[str, Any],
    *,
    hierarchical: bool,
    minimum_ground_accuracy: float | None = None,
) -> tuple[float, ...]:
    """Return a control-free development key aligned to deployment."""

    loss = float(correct_condition["mean_loss"])
    if not hierarchical:
        return (-loss,)
    if minimum_ground_accuracy is None:
        raise ValueError("hierarchical selection requires its ground threshold")
    threshold_qualified = float(
        float(correct_condition["top1_accuracy"]) >= minimum_ground_accuracy
        and float(correct_condition["type_decision_accuracy"])
        >= V102_MINIMUM_TYPE_ACCURACY
    )
    return (
        threshold_qualified,
        float(correct_condition["joint_accuracy"]),
        float(correct_condition["type_decision_accuracy"]),
        float(correct_condition["top1_accuracy"]),
        -loss,
    )


def finish_accumulated_optimizer_step(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    accumulated_rows: int,
    target_rows: int,
) -> bool:
    """Apply one mean-gradient update and report whether it was non-zero.

    Every micro-loss is divided by ``target_rows`` before backward.  The
    rescale below keeps a final partial batch an exact mean as well, rather
    than silently shrinking its update.
    """

    if accumulated_rows < 1 or target_rows < 1 or accumulated_rows > target_rows:
        raise ValueError("invalid v110 gradient-accumulation row count")
    gradients = [
        parameter.grad
        for parameter in model.parameters()
        if parameter.requires_grad and parameter.grad is not None
    ]
    if not gradients or not all(
        bool(torch.isfinite(value).all()) for value in gradients
    ):
        raise RuntimeError("v110 missing or non-finite accumulated gradients")
    if accumulated_rows != target_rows:
        correction = float(target_rows) / float(accumulated_rows)
        for value in gradients:
            value.mul_(correction)
    nonzero = any(bool(value.detach().abs().max() > 0) for value in gradients)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return nonzero


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--label", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--selection-scene-count", type=int, default=29)
    parser.add_argument("--fold-count", type=int, default=1)
    parser.add_argument("--fold-index", type=int, default=0)
    parser.add_argument("--maximum-decisions-per-scene", type=int, default=50)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--selection-interval", type=int, default=250)
    parser.add_argument(
        "--gradient-accumulation-rows",
        type=int,
        default=1,
        help=(
            "Number of independently sampled decision rows whose mean gradient "
            "forms one optimizer update. Steps continue to count sampled rows."
        ),
    )
    parser.add_argument("--learning-rate", type=float, default=3.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-3)
    parser.add_argument("--ranking-margin", type=float, default=0.20)
    parser.add_argument("--control-margin", type=float, default=0.10)
    parser.add_argument("--ranking-weight", type=float, default=0.5)
    parser.add_argument("--control-weight", type=float, default=0.5)
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument(
        "--ranker-variant",
        choices=("v43_flat", *sorted(HIERARCHICAL_RANKER_VARIANTS)),
        default="v43_flat",
    )
    parser.add_argument("--type-decision-weight", type=float, default=0.5)
    parser.add_argument("--within-type-weight", type=float, default=0.5)
    parser.add_argument(
        "--multi-positive-hierarchical-v102",
        action="store_true",
        help=(
            "Train/evaluate the v66 hierarchy with official v86 multi-positive "
            "labels: object-vs-frontier decision plus any-positive grounding "
            "inside the teacher class."
        ),
    )
    parser.add_argument(
        "--positive-set-objective",
        choices=("peak", "probability_mass"),
        default="peak",
        help=(
            "How official multi-positive candidates enter the listwise loss. "
            "probability_mass treats every labeled candidate as valid instead "
            "of suppressing all positives except the current maximum."
        ),
    )
    parser.add_argument(
        "--type-control-weight",
        type=float,
        default=0.5,
        help=(
            "In v102 only, weight the correct-vs-control type-decision "
            "log-probability contrast alongside the candidate contrast."
        ),
    )
    parser.add_argument(
        "--goal-mode",
        choices=("objectnav_category", "frozen_mtu3d_prompt"),
        default="objectnav_category",
    )
    parser.add_argument("--goal-token-dim", type=int, default=768)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def state_dict_sha256(state_dict: Mapping[str, torch.Tensor]) -> str:
    """Hash tensor names, metadata, and bytes without serialization headers."""

    digest = hashlib.sha256()
    for name in sorted(state_dict):
        value = state_dict[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(json.dumps(list(value.shape)).encode("ascii"))
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def cap_rows_per_scene_episode_balanced(
    rows: list[dict[str, Any]], maximum: int
) -> list[dict[str, Any]]:
    """Cap each scene without collapsing back to one long episode.

    Every episode first receives an approximately equal quota.  Within an
    episode, deterministic evenly-spaced decisions cover early, middle, and
    late trajectory stages.  Any unused quota from short episodes is filled
    by a fixed hash order over the remaining decisions.
    """

    if maximum < 1:
        raise ValueError("maximum decisions per scene must be positive")
    by_scene: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_scene.setdefault(str(row["scene_id"]), []).append(row)
    selected: list[dict[str, Any]] = []
    for scene in sorted(by_scene):
        scene_rows = by_scene[scene]
        if len(scene_rows) <= maximum:
            selected.extend(scene_rows)
            continue
        by_episode: dict[str, list[dict[str, Any]]] = {}
        for row in scene_rows:
            by_episode.setdefault(
                str(row["episode_identity_sha256"]), []
            ).append(row)
        episode_ids = sorted(by_episode)
        for values in by_episode.values():
            values.sort(key=lambda row: int(row["decision_index"]))
        base, remainder = divmod(maximum, len(episode_ids))
        chosen_ids: set[tuple[str, int]] = set()
        chosen: list[dict[str, Any]] = []
        for episode_offset, episode_id in enumerate(episode_ids):
            values = by_episode[episode_id]
            quota = base + int(episode_offset < remainder)
            quota = min(quota, len(values))
            if quota < 1:
                continue
            positions = np.linspace(0, len(values) - 1, quota).round().astype(int)
            for position in positions.tolist():
                row = values[int(position)]
                identity = (episode_id, int(row["decision_index"]))
                if identity not in chosen_ids:
                    chosen_ids.add(identity)
                    chosen.append(row)
        if len(chosen) < maximum:
            remaining = [
                row
                for row in scene_rows
                if (
                    str(row["episode_identity_sha256"]),
                    int(row["decision_index"]),
                )
                not in chosen_ids
            ]
            remaining.sort(
                key=lambda row: hashlib.sha256(
                    (
                        f"{CONTROL_SEED}|{scene}|"
                        f"{row['episode_identity_sha256']}|"
                        f"{int(row['decision_index'])}"
                    ).encode()
                ).hexdigest()
            )
            chosen.extend(remaining[: maximum - len(chosen)])
        selected.extend(
            sorted(
                chosen[:maximum],
                key=lambda row: (
                    str(row["episode_identity_sha256"]),
                    int(row["decision_index"]),
                ),
            )
        )
    return selected


def target_tensor(row: Mapping[str, Any], local: Mapping[str, Any]) -> torch.Tensor:
    target = int(row["target_candidate_index"])
    valid = local["query_valid"][0].bool()
    if not 0 <= target < len(valid) or not bool(valid[target]):
        raise RuntimeError("v43 teacher target is outside synchronized candidates")
    return torch.tensor([target], dtype=torch.long, device=valid.device)


def positive_mask_tensor(
    row: Mapping[str, Any], local: Mapping[str, Any]
) -> torch.Tensor:
    """Validate and materialize an official v86 any-positive target mask."""

    if row.get("schema") != "nav3r-objectnav-training-teacher/v86":
        raise RuntimeError("v102 requires official multi-positive v86 labels")
    valid = local["query_valid"].bool()
    candidate_is_object = local.get("candidate_is_object")
    if not torch.is_tensor(candidate_is_object):
        raise RuntimeError("v102 local memory lacks candidate type topology")
    candidate_is_object = candidate_is_object.bool()
    if candidate_is_object.shape != valid.shape:
        raise RuntimeError("v102 candidate type/query masks do not align")
    target = int(row["target_candidate_index"])
    indices = [
        int(value)
        for value in row.get("target_candidate_indices", [target])
    ]
    if (
        not indices
        or indices[0] != target
        or len(set(indices)) != len(indices)
        or int(row.get("target_positive_count", len(indices))) != len(indices)
    ):
        raise RuntimeError("v102 multi-positive target identity is invalid")
    positive = torch.zeros_like(valid)
    for index in indices:
        if not 0 <= index < valid.shape[1] or not bool(valid[0, index]):
            raise RuntimeError("v102 positive target is outside valid candidates")
        if int(candidate_is_object[0, index]) != int(row["decision_label"]):
            raise RuntimeError("v102 positive target leaves its teacher class")
        positive[0, index] = True
    return positive


def multi_positive_log_probability(
    logits: torch.Tensor,
    positive: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    """Log probability mass assigned to any positive under a valid mask."""

    if logits.shape != positive.shape or logits.shape != valid.shape:
        raise ValueError("v102 logit/positive/valid shapes differ")
    finite_valid = valid.bool() & torch.isfinite(logits)
    positive = positive.bool() & finite_valid
    if not bool(finite_valid.any(dim=-1).all()) or not bool(
        positive.any(dim=-1).all()
    ):
        raise ValueError("v102 needs at least one finite candidate and positive")
    return torch.logsumexp(
        logits.masked_fill(~positive, float("-inf")), dim=-1
    ) - torch.logsumexp(
        logits.masked_fill(~finite_valid, float("-inf")), dim=-1
    )


def multi_positive_max_listwise_loss(
    logits: torch.Tensor,
    positive: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    """Top-1-aligned loss: strongest legal positive versus all candidates."""

    if logits.shape != positive.shape or logits.shape != valid.shape:
        raise ValueError("v102 max-listwise masks do not align")
    finite_valid = valid.bool() & torch.isfinite(logits)
    positive = positive.bool() & finite_valid
    if not bool(finite_valid.any(dim=-1).all()) or not bool(
        positive.any(dim=-1).all()
    ):
        raise ValueError("v102 max-listwise needs candidates and positives")
    all_mass = torch.logsumexp(
        logits.masked_fill(~finite_valid, float("-inf")), dim=-1
    )
    positive_peak = logits.masked_fill(~positive, float("-inf")).amax(dim=-1)
    return (all_mass - positive_peak).mean()


def multi_positive_mass_listwise_loss(
    logits: torch.Tensor,
    positive: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    """Negative log probability assigned to the complete legal-positive set."""

    return -multi_positive_log_probability(logits, positive, valid).mean()


def multi_positive_listwise_loss(
    logits: torch.Tensor,
    positive: torch.Tensor,
    valid: torch.Tensor,
    *,
    objective: str,
) -> torch.Tensor:
    if objective == "peak":
        return multi_positive_max_listwise_loss(logits, positive, valid)
    if objective == "probability_mass":
        return multi_positive_mass_listwise_loss(logits, positive, valid)
    raise ValueError(f"unknown multi-positive objective: {objective}")


def multi_positive_hardest_negative_loss(
    logits: torch.Tensor,
    positive: torch.Tensor,
    valid: torch.Tensor,
    margin: float,
) -> torch.Tensor:
    """Require one legal positive to beat the hardest legal negative."""

    finite_valid = valid.bool() & torch.isfinite(logits)
    positive = positive.bool() & finite_valid
    negative = finite_valid & ~positive
    usable = positive.any(dim=-1) & negative.any(dim=-1)
    if not bool(usable.any()):
        finite = logits[finite_valid]
        return finite.sum() * 0.0
    positive_peak = logits.masked_fill(~positive, float("-inf")).amax(dim=-1)
    negative_peak = logits.masked_fill(~negative, float("-inf")).amax(dim=-1)
    return F.relu(
        float(margin) - positive_peak[usable] + negative_peak[usable]
    ).mean()


def hardest_negative_loss(
    logits: torch.Tensor, target: torch.Tensor, margin: float
) -> torch.Tensor:
    valid = torch.isfinite(logits)
    negatives = valid.clone()
    negatives.scatter_(1, target[:, None], False)
    target_score = logits.gather(1, target[:, None]).squeeze(1)
    hardest = logits.masked_fill(~negatives, float("-inf")).amax(dim=-1)
    usable = negatives.any(dim=-1) & torch.isfinite(target_score)
    if not bool(usable.any()):
        # ``logits`` contains -inf at masked candidates.  Summing those and
        # multiplying by zero produces NaN exactly when a hierarchical type
        # has only one valid candidate.  Build a differentiable zero from the
        # finite target scores instead.
        finite_targets = target_score[torch.isfinite(target_score)]
        return finite_targets.sum() * 0.0
    return F.relu(float(margin) - target_score[usable] + hardest[usable]).mean()


def paired_scene_bootstrap(
    correct: Mapping[str, Any], control: Mapping[str, Any], seed: int
) -> dict[str, Any]:
    if len(correct["records"]) != len(control["records"]):
        raise RuntimeError("v43 paired conditions have different lengths")
    scene_loss: dict[str, list[float]] = {}
    scene_accuracy: dict[str, list[float]] = {}
    scene_prediction_change: dict[str, list[float]] = {}
    scene_logit_delta: dict[str, list[float]] = {}
    scene_type_accuracy: dict[str, list[float]] = {}
    scene_joint_accuracy: dict[str, list[float]] = {}
    for good, bad in zip(correct["records"], control["records"]):
        if good["identity"] != bad["identity"]:
            raise RuntimeError("v43 paired condition identity drift")
        scene = str(good["scene"])
        scene_loss.setdefault(scene, []).append(float(bad["loss"] - good["loss"]))
        scene_accuracy.setdefault(scene, []).append(
            float(good["correct"] - bad["correct"])
        )
        if good.get("type_correct") is not None and bad.get("type_correct") is not None:
            scene_type_accuracy.setdefault(scene, []).append(
                float(good["type_correct"] - bad["type_correct"])
            )
        if good.get("joint_correct") is not None and bad.get("joint_correct") is not None:
            scene_joint_accuracy.setdefault(scene, []).append(
                float(good["joint_correct"] - bad["joint_correct"])
            )
        scene_prediction_change.setdefault(scene, []).append(
            float(good["prediction"] != bad["prediction"])
        )
        good_logits = np.asarray(good["valid_logits"], dtype=np.float64)
        bad_logits = np.asarray(bad["valid_logits"], dtype=np.float64)
        if good_logits.shape != bad_logits.shape or not good_logits.size:
            raise RuntimeError("v43 paired condition candidate-logit drift")
        scene_logit_delta.setdefault(scene, []).append(
            float(np.max(np.abs(good_logits - bad_logits)))
        )
    scenes = sorted(scene_loss)
    loss = np.asarray([np.mean(scene_loss[value]) for value in scenes])
    accuracy = np.asarray([np.mean(scene_accuracy[value]) for value in scenes])
    prediction_change = np.asarray(
        [np.mean(scene_prediction_change[value]) for value in scenes]
    )
    logit_delta = np.asarray(
        [np.mean(scene_logit_delta[value]) for value in scenes]
    )
    type_accuracy = (
        np.asarray([np.mean(scene_type_accuracy[value]) for value in scenes])
        if scene_type_accuracy
        else None
    )
    joint_accuracy = (
        np.asarray([np.mean(scene_joint_accuracy[value]) for value in scenes])
        if scene_joint_accuracy
        else None
    )
    rng = np.random.default_rng(int(seed))
    indices = rng.integers(0, len(scenes), size=(BOOTSTRAP_SAMPLES, len(scenes)))

    def interval(values: np.ndarray) -> dict[str, Any]:
        samples = values[indices].mean(axis=1)
        return {
            "low": float(np.quantile(samples, 0.025)),
            "high": float(np.quantile(samples, 0.975)),
            "samples": BOOTSTRAP_SAMPLES,
            "unit": "scene_mean",
        }

    result = {
        "scene_count": len(scenes),
        "loss_margin_positive_means_correct_better": float(loss.mean()),
        "loss_margin_scene_bootstrap_ci95": interval(loss),
        "top1_gain_positive_means_correct_better": float(accuracy.mean()),
        "top1_gain_scene_bootstrap_ci95": interval(accuracy),
        "prediction_change_rate": float(prediction_change.mean()),
        "prediction_change_rate_scene_bootstrap_ci95": interval(
            prediction_change
        ),
        "mean_paired_max_abs_logit_delta": float(logit_delta.mean()),
        "paired_max_abs_logit_delta_scene_bootstrap_ci95": interval(logit_delta),
    }
    if type_accuracy is not None:
        result["type_accuracy_gain_positive_means_correct_better"] = float(
            type_accuracy.mean()
        )
        result["type_accuracy_gain_scene_bootstrap_ci95"] = interval(
            type_accuracy
        )
    if joint_accuracy is not None:
        result["joint_accuracy_gain_positive_means_correct_better"] = float(
            joint_accuracy.mean()
        )
        result["joint_accuracy_gain_scene_bootstrap_ci95"] = interval(
            joint_accuracy
        )
    return result


def main() -> None:
    args = parse_args()
    args.project_root = args.project_root.resolve()
    args.output_dir = args.output_dir.resolve()
    args.label = [path.resolve() for path in args.label]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.project_root))
    from nav3r.integration.ptv3_candidate_token_ranker_v43 import (
        CandidateLocalPTV3TokenRankerV43,
        OBJECTNAV_CATEGORIES,
    )
    from nav3r.integration.ptv3_instruction_token_ranker_v59 import (
        CandidateLocalPTV3InstructionTokenRankerV59,
    )
    from nav3r.integration.ptv3_candidate_type_ranker_v66 import (
        CandidateLocalPTV3TypeRankerV66,
    )
    from nav3r.integration.ptv3_candidate_goal_type_ranker_v104 import (
        CandidateLocalPTV3GoalTypeRankerV104,
    )
    from nav3r.integration.ptv3_candidate_dual_type_ranker_v106 import (
        CandidateLocalPTV3DualTypeRankerV106,
    )
    from nav3r.integration.ptv3_candidate_max_type_ranker_v107 import (
        CandidateLocalPTV3MaxTypeRankerV107,
    )
    from nav3r.integration.ptv3_candidate_geometric_shell_ranker_v140 import (
        CandidateLocalPTV3GeometricShellRankerV140,
    )
    from scripts.train_online_candidate_local_ptv3_mtu3d_v26 import (
        build_wrong_mapping,
        choose_scene_split,
        choose_scene_oof_split,
        load_payload,
        nested_to,
        read_labels,
        shuffle_coordinates,
        shuffle_semantics,
        shuffled_local_memory,
        transplant_local_memory,
        zero_ptv3_backbone,
        zero_semantics,
    )

    if args.steps < 1 or args.selection_interval < 1:
        raise ValueError("v43 steps and selection interval must be positive")
    if args.gradient_accumulation_rows < 1:
        raise ValueError("v110 gradient accumulation rows must be positive")
    if args.steps < args.gradient_accumulation_rows:
        raise ValueError("v110 steps must cover at least one accumulated batch")
    if args.steps % args.gradient_accumulation_rows != 0:
        raise ValueError("v110 steps must be divisible by accumulation rows")
    if args.selection_interval % args.gradient_accumulation_rows != 0:
        raise ValueError(
            "v110 selection interval must be divisible by accumulation rows"
        )
    if args.type_control_weight < 0:
        raise ValueError("v102 type control weight must be non-negative")
    if args.multi_positive_hierarchical_v102 and (
        args.ranker_variant not in HIERARCHICAL_RANKER_VARIANTS
        or args.goal_mode != "objectnav_category"
    ):
        raise ValueError(
            "v102 multi-positive hierarchy requires the ObjectNav v66 ranker"
        )
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested for v43 but unavailable")
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)
    rows = cap_rows_per_scene_episode_balanced(
        read_labels(args.label), args.maximum_decisions_per_scene
    )
    if args.multi_positive_hierarchical_v102 and any(
        row.get("schema") != "nav3r-objectnav-training-teacher/v86"
        for row in rows
    ):
        raise RuntimeError("v102 received a non-v86 teacher label")
    external_rows: list[dict[str, Any]] = []
    split_protocol: dict[str, Any]
    if args.fold_count > 1:
        (
            training_rows,
            selection_rows,
            external_rows,
            split_protocol,
        ) = choose_scene_oof_split(rows, args.fold_count, args.fold_index)
    else:
        if args.fold_index != 0:
            raise ValueError("fold-index must be zero when fold-count is one")
        training_rows, selection_rows = choose_scene_split(
            rows, args.selection_scene_count
        )
        split_protocol = {
            "fold_count": 1,
            "fold_index": 0,
            "selection_scene_count": int(args.selection_scene_count),
            "external_split": None,
        }
    training_scenes = {str(row["scene_id"]) for row in training_rows}
    selection_scenes = {str(row["scene_id"]) for row in selection_rows}
    external_scenes = {str(row["scene_id"]) for row in external_rows}
    if (
        training_scenes & selection_scenes
        or training_scenes & external_scenes
        or selection_scenes & external_scenes
    ):
        raise RuntimeError("v43 training/selection/external scenes overlap")
    if args.goal_mode == "objectnav_category":
        observed_categories = {str(row["object_category"]) for row in rows}
        if not observed_categories <= set(OBJECTNAV_CATEGORIES):
            raise RuntimeError("v43 labels contain an unknown ObjectNav category")
        model_class = {
            "v43_flat": CandidateLocalPTV3TokenRankerV43,
            "v66_type_hierarchical": CandidateLocalPTV3TypeRankerV66,
            "v104_goal_type_hierarchical": CandidateLocalPTV3GoalTypeRankerV104,
            "v106_dual_type_hierarchical": CandidateLocalPTV3DualTypeRankerV106,
            "v107_max_type_hierarchical": CandidateLocalPTV3MaxTypeRankerV107,
            "v140_geometric_shell_hierarchical": (
                CandidateLocalPTV3GeometricShellRankerV140
            ),
        }[args.ranker_variant]
        model = model_class(rank=args.rank, num_heads=args.heads).to(device)
    else:
        if args.ranker_variant != "v43_flat":
            raise ValueError("v66 type hierarchy is ObjectNav-only")
        if args.goal_token_dim < 1:
            raise ValueError("v59 frozen MTU3D goal dimension must be positive")
        model = CandidateLocalPTV3InstructionTokenRankerV59(
            goal_token_dim=args.goal_token_dim,
            rank=args.rank,
            num_heads=args.heads,
        ).to(device)
    initial_ranker_state_sha256 = state_dict_sha256(model.state_dict())
    category_to_index = model.category_to_index
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    generator = torch.Generator(device="cpu")
    generator.manual_seed(args.seed)
    training_wrong = {
        f"wrong_scene_{replica}": build_wrong_mapping(training_rows, replica)
        for replica in range(1, 4)
    }
    selection_wrong = {
        f"wrong_scene_{replica}": build_wrong_mapping(selection_rows, replica)
        for replica in range(1, 4)
    }

    def load_local(row: Mapping[str, Any]) -> dict[str, Any]:
        payload = load_payload(row)
        local = nested_to(payload["local_memory"], device)
        candidate_type = payload["batch"].get("real_obj_pad_masks")
        if not torch.is_tensor(candidate_type):
            raise RuntimeError("candidate cache lacks object/frontier topology")
        local["candidate_is_object"] = candidate_type.to(
            device=device, dtype=torch.bool
        )
        return local

    def goal(row: Mapping[str, Any]) -> Any:
        if args.goal_mode == "objectnav_category":
            return torch.tensor(
                [category_to_index[str(row["object_category"])]],
                dtype=torch.long,
                device=device,
            )
        payload = load_payload(row)
        batch = payload.get("batch") or {}
        tokens = batch.get("mtu3d_goal_tokens")
        valid = batch.get("mtu3d_goal_valid")
        if not torch.is_tensor(tokens) or not torch.is_tensor(valid):
            raise RuntimeError(
                "v59 cache lacks same-forward frozen MTU3D prompt tensors"
            )
        if (
            tokens.ndim != 3
            or tokens.shape[0] != 1
            or tokens.shape[-1] != args.goal_token_dim
            or valid.shape != tokens.shape[:2]
            or not bool(valid.bool().any(dim=1).all())
        ):
            raise RuntimeError("v59 frozen MTU3D prompt tensor shape drift")
        return {
            "goal_tokens": tokens.to(device),
            "goal_valid": valid.to(device=device, dtype=torch.bool),
        }

    def controlled_local(
        name: str,
        local: Mapping[str, Any],
        split_rows: list[dict[str, Any]],
        wrong: Mapping[str, Mapping[int, int]],
        index: int,
        *,
        training_step: int = 0,
    ) -> dict[str, Any]:
        if name == "candidate_binding_shuffle":
            return shuffled_local_memory(
                local, seed=CONTROL_SEED + index + 104729 * training_step
            )
        if name == "semantic_zero":
            return zero_semantics(local)
        if name == "coordinate_shuffle":
            return shuffle_coordinates(local)
        if name == "semantic_shuffle":
            return shuffle_semantics(local)
        if name == "ptv3_backbone_zero":
            return zero_ptv3_backbone(local)
        if name not in wrong:
            raise ValueError(f"unknown v43 control: {name}")
        source = load_local(split_rows[int(wrong[name][index])])
        return transplant_local_memory(
            local,
            source,
            seed=CONTROL_SEED + index + 104729 * training_step,
        )

    def ranker_forward(
        local: Mapping[str, Any], current_goal: Any
    ) -> dict[str, torch.Tensor]:
        if args.ranker_variant in HIERARCHICAL_RANKER_VARIANTS:
            return model(local, current_goal, return_attention=True)
        return {"logits": model(local, current_goal)}

    def type_masked_logits(
        logits: torch.Tensor,
        local: Mapping[str, Any],
        decision_label: int,
    ) -> torch.Tensor:
        candidate_is_object = local["candidate_is_object"].bool()
        same_type = (
            candidate_is_object
            if int(decision_label) == 1
            else ~candidate_is_object
        ) & local["query_valid"].bool()
        return logits.masked_fill(~same_type, float("-inf"))

    @torch.no_grad()
    def evaluate(
        split_rows: list[dict[str, Any]], *, keep_records: bool = False,
        include_controls: bool = True,
    ) -> dict[str, Any]:
        model.eval()
        wrong = {}
        if include_controls:
            wrong = selection_wrong if split_rows is selection_rows else {
                name: build_wrong_mapping(split_rows, replica)
                for replica, name in enumerate(
                    ("wrong_scene_1", "wrong_scene_2", "wrong_scene_3"), start=1
                )
            }
        names = ("correct", *CONTROL_NAMES) if include_controls else ("correct",)
        records = {name: [] for name in names}
        exact_zero = 0
        exact_type_zero = 0
        expected_chance = []
        for index, row in enumerate(split_rows):
            local = load_local(row)
            target = target_tensor(row, local)
            positive = (
                positive_mask_tensor(row, local)
                if args.multi_positive_hierarchical_v102
                else None
            )
            current_goal = goal(row)
            if args.multi_positive_hierarchical_v102:
                assert positive is not None
                teacher_class = (
                    local["candidate_is_object"].bool()
                    if int(row["decision_label"]) == 1
                    else ~local["candidate_is_object"].bool()
                ) & local["query_valid"].bool()
                expected_chance.append(
                    float(positive.sum().item())
                    / max(int(teacher_class.sum().item()), 1)
                )
            else:
                expected_chance.append(
                    1.0 / max(int(local["query_valid"][0].sum().item()), 1)
                )
            condition_locals = {"correct": local}
            if include_controls:
                for name in CONTROL_NAMES:
                    condition_locals[name] = controlled_local(
                        name, local, split_rows, wrong, index
                    )
            for name in names:
                ranker_output = ranker_forward(
                    condition_locals[name], current_goal
                )
                logits = ranker_output["logits"]
                if args.multi_positive_hierarchical_v102:
                    assert positive is not None
                    decision_label = int(row["decision_label"])
                    candidate_valid = (
                        condition_locals[name]["candidate_is_object"].bool()
                        if decision_label == 1
                        else ~condition_locals[name]["candidate_is_object"].bool()
                    ) & condition_locals[name]["query_valid"].bool()
                    candidate_loss = multi_positive_listwise_loss(
                        logits,
                        positive,
                        candidate_valid,
                        objective=args.positive_set_objective,
                    )
                    type_target = torch.tensor(
                        [decision_label], dtype=torch.long, device=device
                    )
                    type_loss = F.cross_entropy(
                        ranker_output["candidate_type_logits"], type_target
                    )
                    loss = float(
                        (candidate_loss + args.type_decision_weight * type_loss)
                        .detach()
                        .cpu()
                    )
                    prediction = int(
                        logits.masked_fill(~candidate_valid, float("-inf"))
                        .argmax(dim=-1)
                        .item()
                    )
                    ground_correct = int(bool(positive[0, prediction]))
                else:
                    loss = float(F.cross_entropy(logits, target).cpu())
                    prediction = int(logits.argmax(dim=-1).item())
                    ground_correct = int(prediction == int(target.item()))
                type_prediction = None
                if "candidate_type_logits" in ranker_output:
                    type_prediction = int(
                        ranker_output["candidate_type_logits"]
                        .argmax(dim=-1)
                        .item()
                    )
                records[name].append(
                    {
                        "identity": (
                            f"{row['episode_identity_sha256']}:"
                            f"{int(row['decision_index'])}"
                        ),
                        "scene": str(row["scene_id"]),
                        "loss": loss,
                        "correct": ground_correct,
                        "joint_correct": (
                            None
                            if type_prediction is None
                            else int(
                                ground_correct
                                and type_prediction == int(row["decision_label"])
                            )
                        ),
                        "prediction": prediction,
                        "target": int(target.item()),
                        "positive_count": (
                            int(positive.sum().item()) if positive is not None else 1
                        ),
                        "decision_label": int(row["decision_label"]),
                        "type_prediction": type_prediction,
                        "type_correct": (
                            None
                            if type_prediction is None
                            else int(type_prediction == int(row["decision_label"]))
                        ),
                        "target_kind": str(row["target_kind"]),
                        "valid_logits": logits[
                            condition_locals[name]["query_valid"].bool()
                        ].detach().float().cpu().tolist(),
                    }
                )
                if name == "ptv3_backbone_zero":
                    valid = condition_locals[name]["query_valid"].bool()
                    exact_zero += int(
                        torch.equal(
                            logits[valid], torch.zeros_like(logits[valid])
                        )
                    )
                    if "candidate_type_logits" in ranker_output:
                        type_valid = ranker_output.get("candidate_type_present")
                        type_valid = (
                            type_valid.bool()
                            if torch.is_tensor(type_valid)
                            else torch.ones_like(
                                ranker_output["candidate_type_logits"],
                                dtype=torch.bool,
                            )
                        )
                        exact_type_zero += int(
                            torch.equal(
                                ranker_output["candidate_type_logits"][type_valid],
                                torch.zeros_like(
                                    ranker_output["candidate_type_logits"][type_valid]
                                ),
                            )
                        )

        conditions = {}
        for name in names:
            values = records[name]
            stratified = {}
            for label, label_name in ((0, "frontier"), (1, "object")):
                subset = [
                    value
                    for value in values
                    if int(value["decision_label"]) == label
                ]
                stratified[label_name] = {
                    "sample_count": len(subset),
                    "mean_loss": (
                        float(np.mean([value["loss"] for value in subset]))
                        if subset
                        else None
                    ),
                    "top1_accuracy": (
                        float(np.mean([value["correct"] for value in subset]))
                        if subset
                        else None
                    ),
                }
            conditions[name] = {
                "sample_count": len(values),
                "scene_count": len({value["scene"] for value in values}),
                "mean_loss": float(np.mean([value["loss"] for value in values])),
                "top1_accuracy": float(
                    np.mean([value["correct"] for value in values])
                ),
                "by_teacher_target_kind": stratified,
                "type_decision_accuracy": (
                    float(
                        np.mean(
                            [
                                value["type_correct"]
                                for value in values
                                if value["type_correct"] is not None
                            ]
                        )
                    )
                    if any(value["type_correct"] is not None for value in values)
                    else None
                ),
                "joint_accuracy": (
                    float(
                        np.mean(
                            [
                                value["joint_correct"]
                                for value in values
                                if value["joint_correct"] is not None
                            ]
                        )
                    )
                    if any(value["joint_correct"] is not None for value in values)
                    else None
                ),
                "mean_positive_count": float(
                    np.mean([value["positive_count"] for value in values])
                ),
                "records": values,
            }
        chance = float(np.mean(expected_chance))
        minimum_top1 = max(0.15, 2.0 * chance)
        if not include_controls:
            for value in conditions.values():
                value.pop("records")
            return {
                "conditions": conditions,
                "uniform_expected_top1_chance": chance,
                "minimum_required_top1": minimum_top1,
                "controls_evaluated": False,
                "strict_information_gate": None,
                "record_count": len(split_rows),
            }
        paired = {
            name: paired_scene_bootstrap(
                conditions["correct"],
                conditions[name],
                CONTROL_SEED + offset,
            )
            for offset, name in enumerate(CONTROL_NAMES, start=1)
        }
        gate = {
            "correct_top1_at_least_15pct_or_2x_chance": (
                conditions["correct"]["top1_accuracy"] >= minimum_top1
            ),
            "correct_top1_gain_at_least_3pp_over_binding_and_wrong_scenes": all(
                conditions["correct"]["top1_accuracy"]
                - conditions[name]["top1_accuracy"]
                >= 0.03
                for name in PRIMARY_CONTROLS
            ),
            "correct_top1_gain_at_least_1pp_over_semantic_and_coordinate_shuffle": all(
                conditions["correct"]["top1_accuracy"]
                - conditions[name]["top1_accuracy"]
                >= 0.01
                for name in ("semantic_shuffle", "coordinate_shuffle")
            ),
            "scene_bootstrap_loss_margin_low_above_zero_primary_controls": all(
                paired[name]["loss_margin_scene_bootstrap_ci95"]["low"] > 0.0
                for name in PRIMARY_CONTROLS
            ),
            "primary_controls_change_prediction_on_at_least_10pct_states": all(
                paired[name]["prediction_change_rate"]
                >= MINIMUM_PRIMARY_PREDICTION_CHANGE_RATE
                for name in PRIMARY_CONTROLS
            ),
            "correct_top1_gain_at_least_3pp_over_ptv3_zero": (
                conditions["correct"]["top1_accuracy"]
                - conditions["ptv3_backbone_zero"]["top1_accuracy"]
                >= MINIMUM_POINT_ZERO_TOP1_GAIN
            ),
            "ptv3_backbone_zero_exact_zero_every_record": (
                exact_zero == len(split_rows)
            ),
        }
        if args.multi_positive_hierarchical_v102:
            gate = {
                "correct_ground_gain_at_least_3pp_over_primary_controls": all(
                    conditions["correct"]["top1_accuracy"]
                    - conditions[name]["top1_accuracy"]
                    >= 0.03
                    for name in PRIMARY_CONTROLS
                ),
                "correct_type_gain_at_least_3pp_over_primary_controls": all(
                    conditions["correct"]["type_decision_accuracy"]
                    - conditions[name]["type_decision_accuracy"]
                    >= 0.03
                    for name in PRIMARY_CONTROLS
                ),
                "correct_joint_gain_at_least_3pp_over_primary_controls": all(
                    conditions["correct"]["joint_accuracy"]
                    - conditions[name]["joint_accuracy"]
                    >= 0.03
                    for name in PRIMARY_CONTROLS
                ),
                "scene_bootstrap_loss_margin_low_above_zero_primary_controls": all(
                    paired[name]["loss_margin_scene_bootstrap_ci95"]["low"] > 0.0
                    for name in PRIMARY_CONTROLS
                ),
                "primary_controls_change_prediction_on_at_least_10pct_states": all(
                    paired[name]["prediction_change_rate"]
                    >= MINIMUM_PRIMARY_PREDICTION_CHANGE_RATE
                    for name in PRIMARY_CONTROLS
                ),
                "correct_ground_at_least_2x_class_random_expectation": (
                    conditions["correct"]["top1_accuracy"] >= 2.0 * chance
                ),
                "correct_type_accuracy_at_least_58pct": (
                    conditions["correct"]["type_decision_accuracy"]
                    >= V102_MINIMUM_TYPE_ACCURACY
                ),
                "ptv3_backbone_zero_exact_zero_every_record": (
                    exact_zero == len(split_rows)
                ),
                "ptv3_backbone_zero_exact_type_zero_every_record": (
                    exact_type_zero == len(split_rows)
                ),
            }
            gate.update(hierarchical_causal_specificity_gate(conditions))
        gate["passed"] = all(gate.values())
        for value in conditions.values():
            value.pop("records")
        result = {
            "conditions": conditions,
            "paired_causal_effects": paired,
            "uniform_expected_top1_chance": chance,
            "minimum_required_top1": minimum_top1,
            "controls_evaluated": True,
            "strict_information_gate": gate,
            "record_count": len(split_rows),
        }
        if keep_records:
            result["records"] = records
        return result

    best_loss = float("inf")
    best_selection_key: tuple[float, ...] | None = None
    best_state = copy.deepcopy(model.state_dict())
    best_step = 0
    best_selection: dict[str, Any] | None = None
    history = []
    optimizer_steps = 0
    nonzero_gradient_steps = 0
    accumulated_gradient_rows = 0
    accumulated_metric_sums = {
        "train_loss": 0.0,
        "train_cross_entropy": 0.0,
        "train_candidate_cross_entropy": 0.0,
        "train_type_cross_entropy": 0.0,
        "train_within_type_cross_entropy": 0.0,
        "train_ranking_loss": 0.0,
        "train_control_contrast_loss": 0.0,
    }
    last_optimizer_batch_metrics: dict[str, float] | None = None
    order = torch.randperm(len(training_rows), generator=generator).tolist()
    cursor = 0
    for step in range(1, args.steps + 1):
        if cursor >= len(order):
            order = torch.randperm(
                len(training_rows), generator=generator
            ).tolist()
            cursor = 0
        row_index = int(order[cursor])
        cursor += 1
        row = training_rows[row_index]
        local = load_local(row)
        target = target_tensor(row, local)
        positive = (
            positive_mask_tensor(row, local)
            if args.multi_positive_hierarchical_v102
            else None
        )
        current_goal = goal(row)
        if not bool(local["local_has_evidence"].any()):
            if args.gradient_accumulation_rows > 1:
                raise RuntimeError(
                    "v110 fixed accumulated batches require evidence in every "
                    "sampled training row"
                )
            continue
        model.train()
        if accumulated_gradient_rows == 0:
            optimizer.zero_grad(set_to_none=True)
        correct_output = ranker_forward(local, current_goal)
        correct_logits = correct_output["logits"]
        if args.multi_positive_hierarchical_v102:
            assert positive is not None
            all_valid = local["query_valid"].bool()
            candidate_ce = multi_positive_listwise_loss(
                correct_logits,
                positive,
                all_valid,
                objective=args.positive_set_objective,
            )
            ranking = multi_positive_hardest_negative_loss(
                correct_logits,
                positive,
                all_valid,
                args.ranking_margin,
            )
        else:
            candidate_ce = F.cross_entropy(correct_logits, target)
            ranking = hardest_negative_loss(
                correct_logits, target, args.ranking_margin
            )
        type_ce = correct_logits.sum() * 0.0
        within_type_ce = correct_logits.sum() * 0.0
        if args.ranker_variant in HIERARCHICAL_RANKER_VARIANTS:
            decision_label = int(row["decision_label"])
            type_target = torch.tensor(
                [decision_label], dtype=torch.long, device=device
            )
            type_ce = F.cross_entropy(
                correct_output["candidate_type_logits"], type_target
            )
            within_logits = type_masked_logits(
                correct_logits, local, decision_label
            )
            if args.multi_positive_hierarchical_v102:
                assert positive is not None
                within_valid = torch.isfinite(within_logits)
                within_type_ce = multi_positive_listwise_loss(
                    within_logits,
                    positive,
                    within_valid,
                    objective=args.positive_set_objective,
                )
                within_ranking = multi_positive_hardest_negative_loss(
                    within_logits,
                    positive,
                    within_valid,
                    args.ranking_margin,
                )
            else:
                within_type_ce = F.cross_entropy(within_logits, target)
                within_ranking = hardest_negative_loss(
                    within_logits, target, args.ranking_margin
                )
            ranking = 0.5 * (ranking + within_ranking)
        ce = (
            candidate_ce
            + args.type_decision_weight * type_ce
            + args.within_type_weight * within_type_ce
        )
        training_controls = (
            "candidate_binding_shuffle",
            f"wrong_scene_{1 + (step - 1) % 3}",
            "coordinate_shuffle",
            "semantic_shuffle",
        )
        if args.multi_positive_hierarchical_v102:
            assert positive is not None
            correct_log_probability = multi_positive_log_probability(
                correct_logits,
                positive,
                local["query_valid"].bool(),
            )
            type_target = torch.tensor(
                [int(row["decision_label"])], dtype=torch.long, device=device
            )
            correct_type_log_probability = F.log_softmax(
                correct_output["candidate_type_logits"], dim=-1
            ).gather(1, type_target[:, None]).squeeze(1)
        else:
            correct_log_probability = F.log_softmax(
                correct_logits, dim=-1
            ).gather(1, target[:, None]).squeeze(1)
            correct_type_log_probability = None
        pair_losses = []
        for name in training_controls:
            control_local = controlled_local(
                name,
                local,
                training_rows,
                training_wrong,
                row_index,
                training_step=step,
            )
            control_output = ranker_forward(control_local, current_goal)
            control_logits = control_output["logits"]
            if args.multi_positive_hierarchical_v102:
                assert positive is not None
                control_log_probability = multi_positive_log_probability(
                    control_logits,
                    positive,
                    control_local["query_valid"].bool(),
                )
                candidate_pair = F.relu(
                    float(args.control_margin)
                    - correct_log_probability
                    + control_log_probability
                ).mean()
                assert correct_type_log_probability is not None
                control_type_log_probability = F.log_softmax(
                    control_output["candidate_type_logits"], dim=-1
                ).gather(1, type_target[:, None]).squeeze(1)
                type_pair = F.relu(
                    float(args.control_margin)
                    - correct_type_log_probability
                    + control_type_log_probability
                ).mean()
                pair_losses.append(
                    candidate_pair + args.type_control_weight * type_pair
                )
            else:
                control_log_probability = F.log_softmax(
                    control_logits, dim=-1
                ).gather(1, target[:, None]).squeeze(1)
                pair_losses.append(
                    F.relu(
                        float(args.control_margin)
                        - correct_log_probability
                        + control_log_probability
                    ).mean()
                )
        control_loss = torch.stack(pair_losses).mean()
        loss = (
            ce
            + args.ranking_weight * ranking
            + args.control_weight * control_loss
        )
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("v43 non-finite training loss")
        (loss / float(args.gradient_accumulation_rows)).backward()
        accumulated_gradient_rows += 1
        current_metrics = {
            "train_loss": float(loss.detach().cpu()),
            "train_cross_entropy": float(ce.detach().cpu()),
            "train_candidate_cross_entropy": float(candidate_ce.detach().cpu()),
            "train_type_cross_entropy": float(type_ce.detach().cpu()),
            "train_within_type_cross_entropy": float(within_type_ce.detach().cpu()),
            "train_ranking_loss": float(ranking.detach().cpu()),
            "train_control_contrast_loss": float(control_loss.detach().cpu()),
        }
        for name, value in current_metrics.items():
            accumulated_metric_sums[name] += value
        if accumulated_gradient_rows == args.gradient_accumulation_rows:
            if finish_accumulated_optimizer_step(
                model,
                optimizer,
                accumulated_rows=accumulated_gradient_rows,
                target_rows=args.gradient_accumulation_rows,
            ):
                nonzero_gradient_steps += 1
            optimizer_steps += 1
            last_optimizer_batch_metrics = {
                name: value / float(accumulated_gradient_rows)
                for name, value in accumulated_metric_sums.items()
            }
            accumulated_gradient_rows = 0
            accumulated_metric_sums = {
                name: 0.0 for name in accumulated_metric_sums
            }

        if (
            step == args.gradient_accumulation_rows
            or step % args.selection_interval == 0
            or step == args.steps
        ):
            if accumulated_gradient_rows != 0 or last_optimizer_batch_metrics is None:
                raise RuntimeError(
                    "v110 checkpoint selection occurred outside an optimizer boundary"
                )
            # Checkpoint selection only needs the correct-cloud supervised
            # loss.  Causal controls are intentionally hidden until the
            # checkpoint is frozen, so they cannot be repeatedly inspected
            # or influence early stopping.  This also avoids re-reading tens
            # of GB of wrong-scene caches at every interval.
            selected = evaluate(selection_rows, include_controls=False)
            correct_selection = selected["conditions"]["correct"]
            selection_loss = float(correct_selection["mean_loss"])
            # The hierarchical deployment succeeds only when the same state
            # has both the right object/frontier type and a positive candidate
            # within that type.  Raw listwise loss alone can prefer an
            # under-confident random initialization over a much more accurate
            # but imperfectly calibrated trained model.  Causal controls stay
            # hidden until the selected checkpoint is frozen.
            selection_key = checkpoint_selection_key(
                correct_selection,
                hierarchical=bool(args.multi_positive_hierarchical_v102),
                minimum_ground_accuracy=(
                    float(selected["minimum_required_top1"])
                    if args.multi_positive_hierarchical_v102
                    else None
                ),
            )
            record = {
                "step": step,
                **last_optimizer_batch_metrics,
                "gradient_accumulation_rows": int(args.gradient_accumulation_rows),
                "optimizer_steps": int(optimizer_steps),
                "selection": selected,
            }
            history.append(record)
            print(json.dumps(record, ensure_ascii=False), flush=True)
            # Controls are deliberately excluded from checkpoint selection.
            # They remain untouched causal tests on the scene-disjoint split.
            if best_selection_key is None or selection_key > best_selection_key:
                best_loss = selection_loss
                best_selection_key = selection_key
                best_step = step
                best_state = copy.deepcopy(model.state_dict())
                best_selection = selected

    model.load_state_dict(best_state)
    final_ranker_state_sha256 = state_dict_sha256(model.state_dict())
    if best_selection is None:
        raise RuntimeError("v43 did not evaluate a checkpoint-selection split")
    checkpoint_selection_summary = best_selection
    # Run the strict correct/wrong/shuffle gate exactly once, after freezing
    # the selected checkpoint.  The external OOF fold below is likewise read
    # once and remains the primary causal evidence.
    best_selection = evaluate(selection_rows)
    checkpoint_schema = (
        "nav3r-candidate-local-ptv3-hierarchical-multipositive-checkpoint/v102"
        if args.multi_positive_hierarchical_v102
        else (
            "nav3r-candidate-local-ptv3-type-ranker-checkpoint/v66"
            if args.ranker_variant in HIERARCHICAL_RANKER_VARIANTS
            else (
                "nav3r-candidate-local-ptv3-token-ranker-checkpoint/v43"
                if args.goal_mode == "objectnav_category"
                else "nav3r-candidate-local-ptv3-instruction-token-ranker-checkpoint/v59"
            )
        )
    )
    checkpoint = {
        "schema": checkpoint_schema,
        "state_dict": {key: value.cpu() for key, value in best_state.items()},
        "model_audit": model.audit(),
        "seed": int(args.seed),
        "best_step": int(best_step),
        "categories": list(model.categories),
        "goal_mode": args.goal_mode,
        "ranker_variant": args.ranker_variant,
        "multi_positive_hierarchical_v102": bool(
            args.multi_positive_hierarchical_v102
        ),
        "positive_set_objective": args.positive_set_objective,
        "goal_token_dim": (
            int(args.goal_token_dim)
            if args.goal_mode == "frozen_mtu3d_prompt"
            else None
        ),
        "rank": int(args.rank),
        "heads": int(args.heads),
        "split_protocol": split_protocol,
    }
    checkpoint_path = args.output_dir / "best_point_ranker.pt"
    torch.save(checkpoint, checkpoint_path)
    external = None
    external_records_path = None
    if external_rows:
        external = evaluate(external_rows, keep_records=True)
        external_records = external.pop("records")
        external_records_path = args.output_dir / "external_records.jsonl"
        with external_records_path.open("w", encoding="utf-8") as stream:
            for condition, values in external_records.items():
                for value in values:
                    stream.write(
                        json.dumps(
                            {"condition": condition, **value},
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
    report_schema = (
        "nav3r-candidate-local-ptv3-hierarchical-multipositive-training/v102"
        if args.multi_positive_hierarchical_v102
        else (
            "nav3r-candidate-local-ptv3-type-ranker-training/v66"
            if args.ranker_variant in HIERARCHICAL_RANKER_VARIANTS
            else (
                "nav3r-candidate-local-ptv3-token-ranker-training/v43"
                if args.goal_mode == "objectnav_category"
                else "nav3r-candidate-local-ptv3-instruction-token-ranker-training/v59"
            )
        )
    )
    report = {
        "schema": report_schema,
        "status": "complete",
        "stage": "point_information_pretraining_not_navigation_metric",
        "official_train_split_only": True,
        "official_hm3d_train_only": args.goal_mode == "objectnav_category",
        "official_r2r_train_only": args.goal_mode == "frozen_mtu3d_prompt",
        "formal_validation_touched": False,
        "formal_hm3d_validation_touched": (
            False if args.goal_mode == "objectnav_category" else None
        ),
        "mtu3d_loaded_or_trained": False,
        "ptv3_backbone_loaded_or_trained": False,
        "frozen_cached_ptv3_features_read_only": True,
        "trainable_module": (
            "candidate_local_ptv3_type_hierarchical_ranker_only"
            if args.ranker_variant in HIERARCHICAL_RANKER_VARIANTS
            else (
                "candidate_local_ptv3_token_ranker_only"
                if args.goal_mode == "objectnav_category"
                else "candidate_local_ptv3_instruction_token_ranker_only"
            )
        ),
        "goal_mode": args.goal_mode,
        "ranker_variant": args.ranker_variant,
        "official_mtu3d_multi_positive_grounding": bool(
            args.multi_positive_hierarchical_v102
        ),
        "positive_set_objective": args.positive_set_objective,
        "hierarchical_metric_definition": (
            "type_decision_then_any_positive_ground_within_teacher_class"
            if args.multi_positive_hierarchical_v102
            else None
        ),
        "object_frontier_hierarchical_supervision": (
            args.ranker_variant in HIERARCHICAL_RANKER_VARIANTS
        ),
        "same_forward_frozen_mtu3d_prompt_tokens_used": (
            args.goal_mode == "frozen_mtu3d_prompt"
        ),
        "second_language_model_loaded_or_trained": False,
        "trainable_parameter_count": sum(
            parameter.numel() for parameter in model.parameters()
        ),
        "training_sampled_row_steps": int(args.steps),
        "gradient_accumulation_rows": int(args.gradient_accumulation_rows),
        "optimizer_gradient_definition": "mean_over_independently_sampled_rows",
        "optimizer_steps": optimizer_steps,
        "nonzero_ranker_gradient_steps": nonzero_gradient_steps,
        "ranker_state_sha256_before_training": initial_ranker_state_sha256,
        "selected_ranker_state_sha256_after_training": final_ranker_state_sha256,
        "selected_ranker_state_changed_from_initialization": (
            final_ranker_state_sha256 != initial_ranker_state_sha256
        ),
        "goal_coordinates_used": False,
        "teacher_used_to_control_rollout": False,
        "teacher_labels_used_only_for_supervised_training": True,
        "checkpoint_selection_uses_controls": False,
        "checkpoint_selection_objective": (
            "lexicographic_absolute_gate_then_joint_then_type_then_ground_then_negative_loss"
            if args.multi_positive_hierarchical_v102
            else "minimum_correct_condition_mean_loss"
        ),
        "selection_controls_evaluated_only_after_checkpoint_freeze": True,
        "controls_used_for_training": True,
        "training_control_conditions": [
            "candidate_binding_shuffle",
            "one_fixed_wrong_scene_replica_per_step",
            "coordinate_shuffle",
            "semantic_shuffle",
        ],
        "not_valid_as_untrained_control_causal_evidence": True,
        "model_audit": model.audit(),
        "label_files": [
            {"path": str(path), "sha256": sha256_file(path)}
            for path in args.label
        ],
        "row_count_after_cap": len(rows),
        "episode_count_after_cap": len(
            {str(row["episode_identity_sha256"]) for row in rows}
        ),
        "training_rows": len(training_rows),
        "selection_rows": len(selection_rows),
        "training_scenes": sorted(training_scenes),
        "selection_scenes": sorted(selection_scenes),
        "external_scenes": sorted(external_scenes),
        "pairwise_scene_overlap_count": {
            "training_selection": 0,
            "training_external": 0,
            "selection_external": 0,
        },
        "split_protocol": split_protocol,
        "best_step": int(best_step),
        "checkpoint_selection_summary": checkpoint_selection_summary,
        "best_selection": best_selection,
        "external_evaluation": external,
        "external_used_for_optimization_or_checkpoint_selection": False,
        "external_records": (
            {
                "path": str(external_records_path),
                "sha256": sha256_file(external_records_path),
            }
            if external_records_path is not None
            else None
        ),
        "predeclared_thresholds": {
            "minimum_absolute_top1": 0.15,
            "minimum_chance_multiplier": 2.0,
            "minimum_top1_gain_primary_controls": 0.03,
            "minimum_top1_gain_semantic_coordinate_shuffle": 0.01,
            "minimum_primary_prediction_change_rate": (
                MINIMUM_PRIMARY_PREDICTION_CHANGE_RATE
            ),
            "minimum_top1_gain_over_ptv3_zero": MINIMUM_POINT_ZERO_TOP1_GAIN,
            "v102_minimum_ground_gain_primary_controls": (
                0.03 if args.multi_positive_hierarchical_v102 else None
            ),
            "v102_minimum_type_gain_primary_controls": (
                0.03 if args.multi_positive_hierarchical_v102 else None
            ),
            "v102_minimum_joint_gain_primary_controls": (
                0.03 if args.multi_positive_hierarchical_v102 else None
            ),
            "v102_minimum_type_accuracy": (
                V102_MINIMUM_TYPE_ACCURACY
                if args.multi_positive_hierarchical_v102
                else None
            ),
            "v102_minimum_ground_random_multiplier": (
                2.0 if args.multi_positive_hierarchical_v102 else None
            ),
            "bootstrap_samples": BOOTSTRAP_SAMPLES,
        },
        "hyperparameters": {
            key: value
            for key, value in vars(args).items()
            if key not in {"project_root", "label", "output_dir", "device"}
        },
        "checkpoint": str(checkpoint_path),
        "history": history,
    }
    report_path = args.output_dir / "training_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"status": "complete", "report": str(report_path)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
