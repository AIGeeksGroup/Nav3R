#!/usr/bin/env python3
"""Scene-disjoint probe for information in frozen PTv3 ObjectNav caches."""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import random
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


CATEGORIES = ("bed", "chair", "plant", "sofa", "toilet", "tv_monitor")


def read_labels(paths: Iterable[Path]) -> list[dict[str, Any]]:
    rows = []
    seen = set()
    for path in paths:
        with path.open("r", encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                identity = (
                    str(row["episode_identity_sha256"]),
                    int(row["decision_index"]),
                )
                if identity in seen:
                    raise RuntimeError(f"duplicate decision: {identity}")
                seen.add(identity)
                if row.get("training_collection_role") != (
                    "scene_disjoint_val_development"
                ):
                    raise RuntimeError("probe accepts isolated development rows only")
                rows.append(row)
    return sorted(
        rows,
        key=lambda row: (
            str(row["scene_id"]),
            str(row["episode_identity_sha256"]),
            int(row["decision_index"]),
        ),
    )


def counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    objects = sum(int(row["decision_label"]) == 1 for row in rows)
    return {"object": objects, "frontier": len(rows) - objects, "total": len(rows)}


def choose_scene_split(
    rows: list[dict[str, Any]], selection_scene_count: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_scene: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_scene.setdefault(str(row["scene_id"]), []).append(row)
    scenes = sorted(by_scene)
    best = None
    best_score = None
    for chosen in itertools.combinations(scenes, selection_scene_count):
        chosen_set = set(chosen)
        selection = [row for scene in chosen for row in by_scene[scene]]
        training = [
            row
            for scene in scenes
            if scene not in chosen_set
            for row in by_scene[scene]
        ]
        split_counts = (counts(training), counts(selection))
        both = all(
            item["object"] > 0 and item["frontier"] > 0
            for item in split_counts
        )
        balance = min(
            item[key]
            for item in split_counts
            for key in ("object", "frontier")
        )
        score = (int(both), balance, -abs(len(selection) - 0.2 * len(rows)))
        if best_score is None or score > best_score:
            best = (training, selection)
            best_score = score
    if best is None:
        raise RuntimeError("no scene-disjoint split")
    return best


def wrong_rows(
    rows: list[dict[str, Any]], index: int, count: int
) -> list[dict[str, Any]]:
    output = []
    for offset in range(1, len(rows)):
        candidate = rows[(index + offset) % len(rows)]
        if str(candidate["scene_id"]) == str(rows[index]["scene_id"]):
            continue
        output.append(candidate)
        if len(output) == count:
            break
    if not output:
        raise RuntimeError("wrong-scene probe needs at least two scenes")
    return output


def load_payload(row: Mapping[str, Any]) -> dict[str, Any]:
    payload = torch.load(
        Path(row["training_cache_path"]), map_location="cpu", weights_only=False
    )
    if payload.get("schema") != "nav3r-online-decision-cache/v20":
        raise RuntimeError("bad cache schema")
    if payload.get("goal_coordinates_in_artifact") is not False:
        raise RuntimeError("goal-coordinate leakage")
    return payload


def candidate_features(
    current: Mapping[str, Any],
    point_source: Mapping[str, Any],
    *,
    category: str,
    shuffle_seed: int | None = None,
    radius_m: float = 2.0,
    neighbors: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch = current["batch"]
    query_count = int(batch["query_pad_masks"][0].sum().item())
    query_locs = batch["ptv3_query_locs"][0, :query_count, :3].float()
    query_scores = torch.nan_to_num(batch["query_scores"][0, :query_count].float())
    real_mask = batch["real_obj_pad_masks"][0, :query_count].float()
    baseline_logits = current["baseline_ground_logits"][0, :query_count].float()
    baseline_logits = torch.nan_to_num(
        baseline_logits, nan=0.0, posinf=20.0, neginf=-20.0
    )

    cache = point_source["point_cache"]
    point_mask = cache["point_token_mask"][0].bool()
    point_features = cache["pooled_backbone_features"][0, point_mask].float()
    point_locs = cache["point_token_locs"][0, point_mask].float()
    point_confidence = cache.get("pooled_confidence")
    if point_confidence is None:
        confidence = torch.ones(len(point_features), dtype=torch.float32)
    else:
        confidence = point_confidence[0, point_mask, 0].float()
    if shuffle_seed is not None and len(point_locs):
        generator = torch.Generator().manual_seed(int(shuffle_seed))
        permutation = torch.randperm(len(point_locs), generator=generator)
        point_locs = point_locs[permutation]
    distances = torch.cdist(query_locs, point_locs)
    k = min(int(neighbors), len(point_locs))
    nearest_distance, nearest_index = torch.topk(
        distances, k=k, dim=1, largest=False
    )
    local_valid = nearest_distance <= float(radius_m)
    weights = torch.exp(-0.5 * nearest_distance.square()) * local_valid.float()
    weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1.0e-8)
    gathered = point_features[nearest_index]
    local_features = (gathered * weights.unsqueeze(-1)).sum(dim=1)
    local_confidence = (confidence[nearest_index] * weights).sum(dim=1)
    local_fraction = local_valid.float().mean(dim=1)

    category_one_hot = torch.zeros((query_count, len(CATEGORIES)))
    category_one_hot[:, CATEGORIES.index(category)] = 1.0
    base = torch.cat(
        (
            baseline_logits[:, None],
            query_scores[:, None],
            real_mask[:, None],
            query_locs / 10.0,
            category_one_hot,
        ),
        dim=1,
    )
    point = torch.cat(
        (local_features, local_confidence[:, None], local_fraction[:, None]),
        dim=1,
    )
    return base, point


class CandidateProbe(nn.Module):
    def __init__(self, base_dim: int, point_dim: int, use_point: bool) -> None:
        super().__init__()
        self.use_point = bool(use_point)
        if self.use_point:
            self.point_projector = nn.Sequential(
                nn.LayerNorm(point_dim),
                nn.Linear(point_dim, 128),
                nn.GELU(),
                nn.Dropout(0.1),
            )
            input_dim = base_dim + 128
        else:
            self.point_projector = None
            input_dim = base_dim
        self.scorer = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, 128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, 1),
        )

    def forward(self, base: torch.Tensor, point: torch.Tensor) -> torch.Tensor:
        if self.use_point:
            features = torch.cat((base, self.point_projector(point)), dim=-1)
        else:
            features = base
        return self.scorer(features).squeeze(-1)


def evaluate(
    model: CandidateProbe,
    examples: list[dict[str, Any]],
    *,
    device: torch.device,
    point_key: str,
) -> dict[str, float]:
    model.eval()
    records = []
    with torch.inference_mode():
        for example in examples:
            base = example["base"].to(device)
            point = example[point_key].to(device)
            logits = model(base, point)
            target = int(example["target"])
            loss = F.cross_entropy(
                logits[None, :], torch.tensor([target], device=device)
            )
            records.append(
                (float(loss.cpu()), int(logits.argmax().item() == target))
            )
    return {
        "count": len(records),
        "mean_loss": float(np.mean([row[0] for row in records])),
        "accuracy": float(np.mean([row[1] for row in records])),
    }


def train_probe(
    *,
    training: list[dict[str, Any]],
    selection: list[dict[str, Any]],
    use_point: bool,
    seed: int,
    steps: int,
    device: torch.device,
) -> tuple[CandidateProbe, dict[str, Any]]:
    base_dim = int(training[0]["base"].shape[-1])
    point_dim = int(training[0]["correct"].shape[-1])
    torch.manual_seed(seed)
    model = CandidateProbe(base_dim, point_dim, use_point).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=1.0e-4)
    rng = random.Random(seed)
    order = list(range(len(training)))
    best_state = copy.deepcopy(model.state_dict())
    best_metrics = evaluate(
        model, selection, device=device, point_key="correct"
    )
    best_step = 0
    history = []
    model.train()
    for step in range(1, steps + 1):
        if (step - 1) % len(order) == 0:
            rng.shuffle(order)
        example = training[order[(step - 1) % len(order)]]
        logits = model(
            example["base"].to(device), example["correct"].to(device)
        )
        target = torch.tensor([int(example["target"])], device=device)
        loss = F.cross_entropy(logits[None, :], target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % 50 == 0 or step == steps:
            metrics = evaluate(
                model, selection, device=device, point_key="correct"
            )
            history.append({"step": step, **metrics})
            key = (metrics["accuracy"], -metrics["mean_loss"])
            best_key = (best_metrics["accuracy"], -best_metrics["mean_loss"])
            if key > best_key:
                best_state = copy.deepcopy(model.state_dict())
                best_metrics = metrics
                best_step = step
            model.train()
    model.load_state_dict(best_state)
    return model, {
        "best_step": best_step,
        "correct": evaluate(model, selection, device=device, point_key="correct"),
        "history": history,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--selection-scene-count", type=int, default=2)
    parser.add_argument("--wrong-negative-count", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("probe requires CUDA")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda:0")
    rows = read_labels(args.label)
    training_rows, selection_rows = choose_scene_split(
        rows, args.selection_scene_count
    )
    payloads = {
        (str(row["episode_identity_sha256"]), int(row["decision_index"])): load_payload(row)
        for row in rows
    }

    def payload(row: Mapping[str, Any]) -> dict[str, Any]:
        return payloads[(str(row["episode_identity_sha256"]), int(row["decision_index"]))]

    def build_examples(
        split_rows: list[dict[str, Any]], *, controls: bool
    ) -> list[dict[str, Any]]:
        examples = []
        for index, row in enumerate(split_rows):
            current = payload(row)
            base, correct = candidate_features(
                current, current, category=str(row["object_category"])
            )
            example = {
                "base": base,
                "correct": correct,
                "target": int(row["target_candidate_index"]),
                "scene_id": str(row["scene_id"]),
            }
            if controls:
                _, shuffled = candidate_features(
                    current,
                    current,
                    category=str(row["object_category"]),
                    shuffle_seed=args.seed * 1_000_003 + index,
                )
                wrong_features = []
                for wrong_row in wrong_rows(
                    split_rows, index, args.wrong_negative_count
                ):
                    _, wrong = candidate_features(
                        current,
                        payload(wrong_row),
                        category=str(row["object_category"]),
                    )
                    wrong_features.append(wrong)
                # Hard negative selection is performed after scoring below.
                example["shuffled"] = shuffled
                example["wrong_candidates"] = wrong_features
            examples.append(example)
        return examples

    training = build_examples(training_rows, controls=False)
    selection = build_examples(selection_rows, controls=True)
    base_model, base_report = train_probe(
        training=training,
        selection=selection,
        use_point=False,
        seed=args.seed,
        steps=args.steps,
        device=device,
    )
    point_model, point_report = train_probe(
        training=training,
        selection=selection,
        use_point=True,
        seed=args.seed,
        steps=args.steps,
        device=device,
    )

    # Evaluate the hardest of three wrong-scene features per decision.
    wrong_records = []
    point_model.eval()
    with torch.inference_mode():
        for example in selection:
            base = example["base"].to(device)
            target = int(example["target"])
            candidates = []
            for wrong in example["wrong_candidates"]:
                logits = point_model(base, wrong.to(device))
                loss = F.cross_entropy(
                    logits[None, :], torch.tensor([target], device=device)
                )
                candidates.append(
                    (float(loss.cpu()), int(logits.argmax().item() == target))
                )
            wrong_records.append(min(candidates, key=lambda row: row[0]))
    wrong_metrics = {
        "count": len(wrong_records),
        "mean_loss": float(np.mean([row[0] for row in wrong_records])),
        "accuracy": float(np.mean([row[1] for row in wrong_records])),
    }
    shuffled_metrics = evaluate(
        point_model, selection, device=device, point_key="shuffled"
    )
    correct = point_report["correct"]
    baseline = base_report["correct"]
    causal_gate = {
        "correct_loss_below_no_point_probe": (
            correct["mean_loss"] < baseline["mean_loss"] - 1.0e-4
        ),
        "correct_loss_below_wrong": (
            correct["mean_loss"] < wrong_metrics["mean_loss"] - 1.0e-4
        ),
        "correct_loss_below_shuffled": (
            correct["mean_loss"] < shuffled_metrics["mean_loss"] - 1.0e-4
        ),
        "correct_accuracy_not_below_no_point_probe": (
            correct["accuracy"] >= baseline["accuracy"]
        ),
    }
    causal_gate["passed"] = all(causal_gate.values())
    report = {
        "schema": "nav3r-frozen-ptv3-information-probe/v23",
        "seed": args.seed,
        "split": {
            "training": counts(training_rows),
            "selection": counts(selection_rows),
            "training_scenes": sorted({row["scene_id"] for row in training_rows}),
            "selection_scenes": sorted({row["scene_id"] for row in selection_rows}),
        },
        "feature_contract": (
            "baseline MTU3D ground logit + allowed goal category + candidate geometry; "
            "point probe additionally receives 8-nearest frozen PTv3 backbone features"
        ),
        "no_point_probe": base_report,
        "point_probe": point_report,
        "wrong_scene_hard_negative": wrong_metrics,
        "shuffled_point_positions": shuffled_metrics,
        "causal_gate": causal_gate,
        "fresh_heldout_test_used": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
