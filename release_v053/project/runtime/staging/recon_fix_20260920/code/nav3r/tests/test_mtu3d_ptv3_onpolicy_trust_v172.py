from __future__ import annotations

import json

import pytest
import torch

from nav3r.integration.mtu3d_ptv3_onpolicy_trust_v172 import (
    MTU3DPTV3OnPolicyTrustV172System,
    V172_ADAPTER_SCHEMA,
    configure_frozen_v172_training,
    load_frozen_v171_early_token_source,
)
from nav3r.tests.test_mtu3d_ptv3_early_token_srt_v170 import (
    _FakeMTU3D,
    _FakePointEncoder,
    _fixture,
)
from scripts.train_online_candidate_local_ptv3_mtu3d_v26 import read_labels
from scripts.train_mtu3d_ptv3_pretrained_ranker_fusion_v44 import (
    partition_rows_by_declared_scene_split,
    reproduce_cached_baseline_with_shared_task,
)


def _v172_fixture():
    _, batch, cache = _fixture()
    # Exercise a real ranking choice: ObjectNav forces frontier through
    # decision index 3, and this fixture exposes two valid frontier queries.
    batch["query_pad_masks"][0, 2] = True
    batch["ptv3_query_locs"][0, 2] = torch.tensor([2.0, 0.0, 0.0])
    batch["nav3r_decision_index"] = torch.tensor([0])
    torch.manual_seed(17201)
    system = MTU3DPTV3OnPolicyTrustV172System(
        _FakePointEncoder(),
        _FakeMTU3D(),
        point_feature_dim=8,
        semantic_feature_dim=8,
    )
    with torch.no_grad():
        for layer in system.point_memory_adapter.layers.values():
            layer.gate_raw.fill_(0.5)
    return system, batch, cache


def test_v172_initial_public_abstention_is_exact_but_raw_early_source_changes():
    system, batch, cache = _v172_fixture()
    system.eval()
    baseline = system.navigation_model(dict(batch))
    local = system.prepare_local_memory(batch, cache)
    raw = system.forward_public_from_local_memory(
        dict(batch), local, baseline_output=baseline, gate_mode="raw"
    )
    public = system.forward_public_from_local_memory(
        dict(batch), local, baseline_output=baseline, gate_mode="public"
    )
    assert not torch.equal(raw["ground_logits"], baseline["ground_logits"])
    assert raw["v172_advantage_probe_features"].shape == (1, 19)
    assert len(raw["v172_advantage_probe_feature_names"]) == 19
    assert bool(torch.isfinite(raw["v172_advantage_probe_features"]).all())
    assert torch.equal(public["ground_logits"], baseline["ground_logits"])
    assert torch.equal(public["decision_logits"], baseline["decision_logits"])


def test_v172_open_gate_is_bounded_and_inactive_class_is_exact_baseline():
    system, batch, cache = _v172_fixture()
    with torch.no_grad():
        system.point_memory_adapter.trust_up.bias.fill_(4.0)
        system.point_memory_adapter.trust_scale_raw.fill_(4.0)
    system.eval()
    baseline = system.navigation_model(dict(batch))
    output = system.forward_public_from_point_cache(
        dict(batch), cache, baseline_output=baseline, gate_mode="public"
    )
    active = output["v172_online_candidate_class_mask"]
    delta = output["ground_logits"] - baseline["ground_logits"]
    assert bool(output["v172_hard_gate"].item())
    assert not torch.equal(output["ground_logits"], baseline["ground_logits"])
    assert torch.equal(delta.masked_select(~active), torch.zeros_like(delta.masked_select(~active)))
    assert float(delta.abs().max()) <= system.point_memory_adapter.residual_maximum + 1.0e-6
    assert torch.equal(output["decision_logits"], baseline["decision_logits"])


def test_v172_ptv3_zero_is_exact_baseline_even_with_open_trust_gate():
    system, batch, cache = _v172_fixture()
    with torch.no_grad():
        system.point_memory_adapter.trust_up.bias.fill_(4.0)
    system.eval()
    baseline = system.navigation_model(dict(batch))
    local = system.prepare_local_memory(batch, cache)
    local["local_backbone_features"].zero_()
    output = system.forward_public_from_local_memory(
        dict(batch), local, baseline_output=baseline, gate_mode="public"
    )
    assert torch.equal(output["ground_logits"], baseline["ground_logits"])
    assert torch.equal(output["decision_logits"], baseline["decision_logits"])


def test_v172_training_boundary_freezes_v171_and_base_models():
    system, _, _ = _v172_fixture()
    report = configure_frozen_v172_training(system)
    assert report["architecture_audit"]["schema"] == V172_ADAPTER_SCHEMA
    assert report["architecture_audit"]["training_state_distribution"] == (
        "frozen_v171_onpolicy_official_hm3d_train"
    )
    assert report["trainable_parameter_count"] > 0
    assert all(not parameter.requires_grad for parameter in system.navigation_model.parameters())
    assert all(not parameter.requires_grad for parameter in system.point_encoder.parameters())
    assert all(
        not parameter.requires_grad
        for layer in system.point_memory_adapter.layers.values()
        for parameter in layer.parameters()
    )


def test_v172_applies_shared_point_free_task_delta_once_before_trust():
    system, batch, cache = _v172_fixture()
    with torch.no_grad():
        system.point_memory_adapter.trust_up.bias.fill_(4.0)
    system.eval()
    raw_baseline = system.navigation_model(dict(batch))
    task_delta = torch.full_like(raw_baseline["ground_logits"], 0.375)
    baseline = dict(raw_baseline)
    baseline["ground_logits"] = raw_baseline["ground_logits"] + task_delta
    baseline["og3d_logits"] = baseline["ground_logits"]
    baseline["mtu3d_task_ground_delta"] = task_delta
    local = system.prepare_local_memory(batch, cache)
    plain = system.forward_public_from_local_memory(
        dict(batch), local, baseline_output=raw_baseline, gate_mode="public"
    )
    output = system.forward_public_from_local_memory(
        dict(batch), local, baseline_output=baseline, gate_mode="public"
    )
    # The point-only early source and the frozen task baseline share the same
    # task residual, so it cancels out of the point delta rather than being
    # subtracted or added a second time.
    assert output["v172_shared_task_ground_delta_applied_once"] is True
    assert torch.equal(
        output["v172_early_source_ground_logits"],
        plain["v172_early_source_ground_logits"] + task_delta,
    )
    assert torch.equal(output["decision_logits"], baseline["decision_logits"])


def test_v172_frozen_v171_source_loader_requires_complete_exact_topology():
    source, _, _ = _v172_fixture()
    target, _, _ = _v172_fixture()
    source_state = {
        name: parameter.detach().clone()
        for name, parameter in source.named_parameters()
        if name.startswith("point_memory_adapter.layers.")
    }
    with torch.no_grad():
        for layer in target.point_memory_adapter.layers.values():
            for parameter in layer.parameters():
                parameter.zero_()
    report = load_frozen_v171_early_token_source(target, source_state)
    assert report["complete"] is True
    assert report["parameter_count"] == len(source_state)
    target_named = dict(target.named_parameters())
    assert all(
        torch.equal(target_named[name], value)
        for name, value in source_state.items()
    )


def test_v172_onpolicy_rows_require_explicit_narrow_loader_allowance(tmp_path):
    label = tmp_path / "teacher.jsonl"
    rows = []
    for index in range(8):
        cache = tmp_path / f"cache_{index}.pt"
        cache.write_bytes(b"cache")
        rows.append(
            {
                "schema": "nav3r-objectnav-training-teacher/v86",
                "split": "train",
                "training_collection_role": "official_train",
                "computed_after_policy_decision": True,
                "used_to_control_rollout": False,
                "teacher_coordinates_used_for_control": False,
                "goal_coordinates_in_training_cache": False,
                "rollout_policy": "frozen_v171_point_policy",
                "episode_identity_sha256": f"episode-{index}",
                "decision_index": 0,
                "scene_id": f"scene-{index}",
                "training_cache_path": str(cache),
            }
        )
    label.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="unapproved rollout policy"):
        read_labels([label])
    accepted = read_labels(
        [label], allowed_rollout_policies={"frozen_v171_point_policy"}
    )
    assert len(accepted) == 8
    with pytest.raises(ValueError, match="unapproved rollout policy"):
        read_labels([label], allowed_rollout_policies={"some_other_policy"})


def test_v172_reuses_declared_scene_split_instead_of_rebalancing_rows():
    rows = [
        {"scene_id": "train-a", "decision_label": 0, "row": 0},
        {"scene_id": "train-a", "decision_label": 1, "row": 1},
        {"scene_id": "train-b", "decision_label": 0, "row": 2},
        {"scene_id": "select-a", "decision_label": 0, "row": 3},
        {"scene_id": "select-b", "decision_label": 1, "row": 4},
    ]
    training, selection = partition_rows_by_declared_scene_split(
        rows,
        training_scenes=["train-a", "train-b"],
        selection_scenes=["select-a", "select-b"],
    )
    assert {row["scene_id"] for row in training} == {"train-a", "train-b"}
    assert {row["scene_id"] for row in selection} == {"select-a", "select-b"}
    with pytest.raises(RuntimeError, match="overlaps"):
        partition_rows_by_declared_scene_split(
            rows,
            training_scenes=["train-a", "train-b"],
            selection_scenes=["train-b", "select-a", "select-b"],
        )
    with pytest.raises(RuntimeError, match="exactly cover"):
        partition_rows_by_declared_scene_split(
            rows,
            training_scenes=["train-a"],
            selection_scenes=["select-a", "select-b"],
        )


def test_v172_cache_reproduces_shared_task_baseline_not_raw_mtu3d():
    class _TaskAdapter:
        @staticmethod
        def apply(output, batch, gate_mode):
            assert gate_mode == "public"
            result = dict(output)
            delta = batch["task_delta"]
            result["ground_logits"] = result["ground_logits"] + delta
            result["decision_logits"] = result["decision_logits"] - delta
            result["mtu3d_task_ground_delta"] = delta
            return result

    fresh = {
        "ground_logits": torch.tensor([[1.0, -1.0]]),
        "decision_logits": torch.tensor([[0.5, -0.5]]),
    }
    batch = {"task_delta": torch.tensor([[0.25, -0.25]])}
    cached = {
        "ground_logits": torch.tensor([[1.25, -1.25]]),
        "decision_logits": torch.tensor([[0.25, -0.25]]),
    }
    reproduced = reproduce_cached_baseline_with_shared_task(
        fresh,
        cached,
        shared_task_adapter=_TaskAdapter(),
        batch=batch,
        cache_contains_shared_task_logits=True,
    )
    assert torch.equal(reproduced["ground_logits"], cached["ground_logits"])
    assert torch.equal(reproduced["decision_logits"], cached["decision_logits"])
    with pytest.raises(RuntimeError, match="raw_frozen_mtu3d"):
        reproduce_cached_baseline_with_shared_task(
            fresh,
            cached,
            shared_task_adapter=_TaskAdapter(),
            batch=batch,
            cache_contains_shared_task_logits=False,
        )
