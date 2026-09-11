#!/usr/bin/env python3
"""Audit where ObjectNav v152 counterfactual sensitivity disappears.

This is a train/held-out-train diagnostic, not a navigation metric.  It verifies
that each intervention changes the cached candidate-local inputs, then measures
the resulting change in the frozen v107 candidate context, the v152 reliability
features, and the actual layer-3 query update.  Labels are used only to recover
the preregistered held-out-train scene list and are never used in the measured
feature differences.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F


CONDITIONS = (
    "coordinate_shuffle",
    "semantic_shuffle",
    "candidate_binding_shuffle",
    "wrong_scene_1",
    "ptv3_backbone_zero",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--label", type=Path, required=True)
    parser.add_argument("--ranker-checkpoint", type=Path, required=True)
    parser.add_argument("--adapter-checkpoint", type=Path, required=True)
    parser.add_argument("--training-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--maximum-decisions-per-scene", type=int, default=96)
    parser.add_argument("--maximum-rows", type=int, default=600)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def _changed(a: torch.Tensor, b: torch.Tensor) -> bool:
    return not torch.equal(a.detach().cpu(), b.detach().cpu())


def _relative_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.detach().float()
    b = b.detach().float()
    return float((a - b).norm() / a.norm().clamp_min(1.0e-12))


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.detach().float().reshape(-1)
    b = b.detach().float().reshape(-1)
    if not a.numel() or not b.numel():
        return 1.0
    return float(F.cosine_similarity(a, b, dim=0, eps=1.0e-12))


def _summary(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    if not len(array):
        return {"mean": 0.0, "median": 0.0, "p90": 0.0}
    return {
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "p90": float(np.quantile(array, 0.90)),
    }


def _select_evenly(rows: list[dict[str, Any]], maximum: int) -> list[dict[str, Any]]:
    if len(rows) <= maximum:
        return rows
    indices = np.linspace(0, len(rows) - 1, maximum).round().astype(int)
    return [rows[int(index)] for index in indices.tolist()]


def main() -> int:
    args = parse_args()
    import sys

    sys.path.insert(0, str(args.project_root))
    from nav3r.integration.mtu3d_ptv3_advantage_query_fusion_v152 import (
        FrozenV102AdvantageQueryFusionV152,
    )
    from nav3r.integration.ptv3_candidate_max_type_ranker_v107 import (
        CandidateLocalPTV3MaxTypeRankerV107,
    )
    from scripts.train_online_candidate_local_ptv3_mtu3d_v26 import (
        build_wrong_mapping,
        load_decision,
        shuffle_coordinates,
        shuffle_semantics,
        shuffled_local_memory,
        transplant_local_memory,
        zero_ptv3_backbone,
        read_labels,
    )
    from scripts.train_ptv3_candidate_token_ranker_v43 import (
        cap_rows_per_scene_episode_balanced,
    )

    device = torch.device(args.device)
    report = json.loads(args.training_report.read_text(encoding="utf-8"))
    selection_scenes = set(report["selection_scenes"])
    rows = read_labels([args.label])
    rows = cap_rows_per_scene_episode_balanced(
        rows, args.maximum_decisions_per_scene
    )
    rows = [row for row in rows if str(row["scene_id"]) in selection_scenes]
    rows = _select_evenly(rows, args.maximum_rows)
    if not rows:
        raise RuntimeError("v152 sensitivity audit selected no held-out-train rows")
    wrong = build_wrong_mapping(rows, replica=1)

    ranker_payload = torch.load(
        args.ranker_checkpoint, map_location="cpu", weights_only=False
    )
    ranker = CandidateLocalPTV3MaxTypeRankerV107(
        categories=ranker_payload["categories"],
        rank=int(ranker_payload["rank"]),
        num_heads=int(ranker_payload["heads"]),
    ).to(device)
    ranker.load_state_dict(ranker_payload["state_dict"], strict=True)
    ranker.eval()

    adapter_payload = torch.load(
        args.adapter_checkpoint, map_location="cpu", weights_only=False
    )
    fusion = FrozenV102AdvantageQueryFusionV152(
        ranker,
        hidden_size=int(adapter_payload["architecture"]["hidden_size"]),
        bridge_rank=int(adapter_payload["architecture"]["bridge_rank"]),
        ranker_checkpoint_sha256=str(
            adapter_payload["architecture"]["ranker_checkpoint_sha256"]
        ),
    ).to(device)
    adapter_state = adapter_payload["state_dict"]
    own_parameters = dict(fusion.named_parameters())
    loaded = []
    for key, value in adapter_state.items():
        prefix = "point_memory_adapter."
        if not key.startswith(prefix):
            continue
        name = key[len(prefix) :]
        if name not in own_parameters:
            raise KeyError(f"unknown v152 adapter parameter: {name}")
        own_parameters[name].data.copy_(value.to(own_parameters[name]))
        loaded.append(name)
    expected = {
        "advantage_weight",
        "advantage_bias",
        "scale_raw",
        "bridge_down.weight",
        "bridge_up.weight",
    }
    if set(loaded) != expected:
        raise RuntimeError(f"v152 adapter state incomplete: {sorted(loaded)}")
    fusion.eval()

    metrics: dict[str, dict[str, list[float] | int]] = {
        name: {
            "rows": 0,
            "input_changed_rows": 0,
            "active_topology_changed_rows": 0,
            "ranker_prediction_changed_rows": 0,
            "ranker_context_exact_rows": 0,
            "gate_features_exact_rows": 0,
            "query_update_exact_rows": 0,
            "context_relative_l2": [],
            "context_cosine": [],
            "logit_mean_absolute_change": [],
            "gate_feature_relative_l2": [],
            "query_update_relative_l2": [],
        }
        for name in CONDITIONS
    }
    changed_fields: dict[str, dict[str, int]] = {name: {} for name in CONDITIONS}

    def prepare(
        local: Mapping[str, Any], batch: Mapping[str, Any], row: Mapping[str, Any]
    ) -> dict[str, Any]:
        output = dict(local)
        output["candidate_is_object"] = batch["real_obj_pad_masks"].bool()
        output["goal_category_index"] = torch.tensor(
            [ranker.category_to_index[str(row["object_category"])]],
            dtype=torch.long,
            device=device,
        )
        return output

    def rank(
        memory: Mapping[str, Any], baseline: Mapping[str, torch.Tensor]
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        enriched = dict(memory)
        enriched["baseline_ground_logits"] = baseline["ground_logits"]
        enriched["baseline_decision_logits"] = baseline["decision_logits"]
        ranked = ranker(
            enriched, enriched["goal_category_index"], return_attention=True
        )
        features = fusion._gate_features(enriched, ranked)
        dtype = fusion.bridge_down.weight.dtype
        context = ranked["candidate_context"].to(dtype)
        delta = fusion.bridge_up(
            F.gelu(fusion.bridge_down(fusion.context_norm(context)))
        )
        reliability = torch.sigmoid(
            (features.to(dtype) * fusion.advantage_weight.to(dtype)).sum(dim=-1)
            + fusion.advantage_bias.to(dtype)
        )
        update = (
            delta
            * reliability.unsqueeze(-1)
            * ranked["active"].unsqueeze(-1).to(dtype)
            * torch.tanh(fusion.scale_raw).to(dtype)
        )
        return ranked, features, update

    with torch.no_grad():
        for row_index, row in enumerate(rows):
            batch, local, _, baseline = load_decision(row, device)
            correct = prepare(local, batch, row)
            correct_ranked, correct_features, correct_update = rank(correct, baseline)
            controls: dict[str, dict[str, Any]] = {
                "coordinate_shuffle": shuffle_coordinates(
                    local, seed=2026081702 + row_index
                ),
                "semantic_shuffle": shuffle_semantics(
                    local, seed=2026081702 + row_index
                ),
                "candidate_binding_shuffle": shuffled_local_memory(
                    local, seed=2026081702 + row_index
                ),
                "ptv3_backbone_zero": zero_ptv3_backbone(local),
            }
            source_index = int(wrong[row_index])
            _, source, _, _ = load_decision(rows[source_index], device)
            controls["wrong_scene_1"] = transplant_local_memory(
                local, source, seed=2026081702 + row_index
            )
            for condition, raw_control in controls.items():
                control = prepare(raw_control, batch, row)
                ranked, features, update = rank(control, baseline)
                record = metrics[condition]
                record["rows"] += 1
                tensor_keys = sorted(
                    key
                    for key in set(local).intersection(raw_control)
                    if torch.is_tensor(local[key]) and torch.is_tensor(raw_control[key])
                )
                fields = [key for key in tensor_keys if _changed(local[key], raw_control[key])]
                record["input_changed_rows"] += int(bool(fields))
                for key in fields:
                    changed_fields[condition][key] = (
                        changed_fields[condition].get(key, 0) + 1
                    )
                record["active_topology_changed_rows"] += int(
                    _changed(correct_ranked["active"], ranked["active"])
                )
                valid = correct["query_valid"].bool()
                if bool(valid.any()):
                    correct_context = correct_ranked["candidate_context"][valid]
                    control_context = ranked["candidate_context"][valid]
                    exact_context = torch.equal(correct_context, control_context)
                    record["ranker_context_exact_rows"] += int(exact_context)
                    record["context_relative_l2"].append(
                        _relative_l2(correct_context, control_context)
                    )
                    record["context_cosine"].append(
                        _cosine(correct_context, control_context)
                    )
                    correct_logits = correct_ranked["logits"][valid]
                    control_logits = ranked["logits"][valid]
                    record["logit_mean_absolute_change"].append(
                        float((correct_logits - control_logits).abs().mean())
                    )
                    record["ranker_prediction_changed_rows"] += int(
                        int(correct_logits.argmax()) != int(control_logits.argmax())
                    )
                    correct_gate = correct_features[valid]
                    control_gate = features[valid]
                    record["gate_features_exact_rows"] += int(
                        torch.equal(correct_gate, control_gate)
                    )
                    record["gate_feature_relative_l2"].append(
                        _relative_l2(correct_gate, control_gate)
                    )
                    correct_delta = correct_update[valid]
                    control_delta = update[valid]
                    record["query_update_exact_rows"] += int(
                        torch.equal(correct_delta, control_delta)
                    )
                    record["query_update_relative_l2"].append(
                        _relative_l2(correct_delta, control_delta)
                    )

    summaries = {}
    for condition, raw in metrics.items():
        count = int(raw["rows"])
        summaries[condition] = {
            "row_count": count,
            "input_changed_row_fraction": float(raw["input_changed_rows"]) / count,
            "changed_input_fields": changed_fields[condition],
            "active_topology_changed_row_fraction": float(
                raw["active_topology_changed_rows"]
            )
            / count,
            "ranker_prediction_changed_row_fraction": float(
                raw["ranker_prediction_changed_rows"]
            )
            / count,
            "ranker_context_exact_row_fraction": float(
                raw["ranker_context_exact_rows"]
            )
            / count,
            "gate_features_exact_row_fraction": float(
                raw["gate_features_exact_rows"]
            )
            / count,
            "query_update_exact_row_fraction": float(
                raw["query_update_exact_rows"]
            )
            / count,
            "context_relative_l2": _summary(raw["context_relative_l2"]),
            "context_cosine": _summary(raw["context_cosine"]),
            "logit_mean_absolute_change": _summary(
                raw["logit_mean_absolute_change"]
            ),
            "gate_feature_relative_l2": _summary(
                raw["gate_feature_relative_l2"]
            ),
            "query_update_relative_l2": _summary(
                raw["query_update_relative_l2"]
            ),
        }
    coordinate = summaries["coordinate_shuffle"]
    gates = {
        "every_control_changes_cached_input_on_every_row": all(
            value["input_changed_row_fraction"] == 1.0
            for value in summaries.values()
        ),
        "coordinate_control_reaches_frozen_ranker_context": (
            coordinate["ranker_context_exact_row_fraction"] < 0.05
            and coordinate["context_relative_l2"]["median"] > 0.01
        ),
        "coordinate_control_reaches_v152_query_update": (
            coordinate["query_update_exact_row_fraction"] < 0.05
            and coordinate["query_update_relative_l2"]["median"] > 0.01
        ),
    }
    diagnosis = (
        "input_control_broken"
        if not gates["every_control_changes_cached_input_on_every_row"]
        else (
            "frozen_v107_context_coordinate_insensitive"
            if not gates["coordinate_control_reaches_frozen_ranker_context"]
            else (
                "v152_bridge_or_gate_suppresses_coordinate_signal"
                if not gates["coordinate_control_reaches_v152_query_update"]
                else "coordinate_signal_reaches_v152_update"
            )
        )
    )
    output = {
        "schema": "nav3r-objectnav-v152-feature-sensitivity-audit/v1",
        "status": "pass" if gates["every_control_changes_cached_input_on_every_row"] else "fail",
        "role": "held-out-train chain diagnostic; not a navigation metric",
        "row_count": len(rows),
        "scene_count": len({str(row["scene_id"]) for row in rows}),
        "formal_hm3d_validation_touched": False,
        "public_fusion_scale": float(torch.tanh(fusion.scale_raw).cpu()),
        "conditions": summaries,
        "gates": gates,
        "diagnosis": diagnosis,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": output["status"], "diagnosis": diagnosis, "output": str(args.output)}))
    return 0 if output["status"] == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
