from __future__ import annotations

from pathlib import Path

import torch

from nav3r.integration.mtu3d_ptv3_layer34_quality_gate_v182 import (
    MTU3DPTV3Layer34QualityV182System,
    V182_GATE_PARAMETER_FRAGMENTS,
    configure_v182_gate_training,
    configure_v182_source_training,
    load_frozen_v182_source,
    v182_source_state,
)
from nav3r.integration.mtu3d_ptv3_early_quality_gate_v178 import (
    V178_RECONSTRUCTION_FEATURE_COUNT,
)
from nav3r.tests.test_mtu3d_ptv3_candidate_memory_v76 import _fixture as _v76_fixture
from scripts.train_online_candidate_local_ptv3_mtu3d_v26 import zero_ptv3_backbone


def _fixture():
    old, batch, cache = _v76_fixture()
    system = MTU3DPTV3Layer34QualityV182System(
        old.point_encoder,
        old.navigation_model,
        point_feature_dim=8,
        semantic_feature_dim=8,
        shells=((0.0, 0.5, 2), (0.5, 1.5, 2), (1.5, 3.0, 2)),
        attention_rank=4,
        lora_rank=2,
        quality_rank=2,
        quality_hidden_dim=4,
    )
    batch["real_obj_pad_masks"] = torch.tensor([[True, False, False]])
    local = system.prepare_local_memory(batch, cache)
    local["reconstruction_quality_features"] = torch.ones(
        (1, V178_RECONSTRUCTION_FEATURE_COUNT)
    )
    return system, batch, local


def _forward(system, batch, local, mode):
    baseline = system.navigation_model(dict(batch))
    output = system.forward_public_from_local_memory(
        dict(batch), local, baseline_output=baseline, gate_mode=mode
    )
    return baseline, output


def test_v182_is_one_layer3_to_layer4_read_and_phase_boundaries_are_disjoint():
    system, _, _ = _fixture()
    source = configure_v182_source_training(system)
    audit = source["architecture_audit"]
    assert audit["insertion_count_per_forward"] == 1
    assert audit["human_insertion_after_layer"] == 3
    assert audit["human_insertion_before_layer"] == 4
    assert audit["quality_gate_formula"] == (
        "tanh(candidate_score)*Q_recon*has_local_ptv3"
    )
    assert all(
        not any(fragment in name for fragment in V182_GATE_PARAMETER_FRAGMENTS)
        for name in source["trainable_names"]
    )
    # The v77 source has its own point-confidence projection named quality_key;
    # it is source content, not part of the independent v182 reliability gate.
    assert any(name.endswith("fusion.quality_key.weight") for name in source["trainable_names"])
    gate = configure_v182_gate_training(system)
    assert gate["trainable_names"]
    assert all(
        any(fragment in name for fragment in V182_GATE_PARAMETER_FRAGMENTS)
        for name in gate["trainable_names"]
    )
    assert all(
        not parameter.requires_grad for parameter in system.navigation_model.parameters()
    )
    assert all(not parameter.requires_grad for parameter in system.point_encoder.parameters())


def test_v182_online_local_memory_binds_frozen_mtu3d_candidate_topology():
    system, batch, local = _fixture()
    assert torch.equal(
        local["candidate_is_object"], batch["real_obj_pad_masks"]
    )
    mismatched = dict(local)
    mismatched["candidate_is_object"] = ~batch["real_obj_pad_masks"]
    baseline = system.navigation_model(dict(batch))
    try:
        system.forward_public_from_local_memory(
            dict(batch), mismatched, baseline_output=baseline, gate_mode="public"
        )
    except RuntimeError as error:
        assert "cached candidate types disagree" in str(error)
    else:
        raise AssertionError("v182 must fail closed on candidate topology drift")


def test_v182_public_initialization_off_and_ptv3_zero_are_exact_baseline():
    system, batch, local = _fixture()
    baseline, initial = _forward(system, batch, local, "public")
    assert torch.equal(initial["ground_logits"], baseline["ground_logits"])
    assert torch.equal(initial["decision_logits"], baseline["decision_logits"])
    baseline, off = _forward(system, batch, local, "off")
    assert torch.equal(off["ground_logits"], baseline["ground_logits"])
    assert torch.equal(off["decision_logits"], baseline["decision_logits"])

    with torch.no_grad():
        system.point_memory_adapter.fusion.quality_score_up.bias.fill_(2.0)
    baseline, zero = _forward(system, batch, zero_ptv3_backbone(local), "public")
    assert torch.equal(zero["ground_logits"], baseline["ground_logits"])
    assert torch.equal(zero["decision_logits"], baseline["decision_logits"])


def test_v182_quality_and_content_multipliers_control_the_learned_source():
    system, batch, local = _fixture()
    configure_v182_gate_training(system)
    fusion = system.point_memory_adapter.fusion
    with torch.no_grad():
        fusion.gate_raw.fill_(0.5)
    baseline, source = _forward(system, batch, local, "source_public")
    assert not torch.equal(source["ground_logits"], baseline["ground_logits"])

    with torch.no_grad():
        fusion.quality_score_up.bias.fill_(2.0)
    baseline, opened = _forward(system, batch, local, "public")
    assert not torch.equal(opened["ground_logits"], baseline["ground_logits"])
    # V182 is inserted before frozen layer 4, so the unmodified downstream
    # decision head is allowed to respond to the changed candidate queries.
    assert not torch.equal(opened["decision_logits"], baseline["decision_logits"])
    assert all(
        not parameter.requires_grad for parameter in system.navigation_model.parameters()
    )
    audit = fusion.last_gate_audit()
    assert audit["nonzero_candidate_count"] > 0
    assert audit["mean_reconstruction_quality"] == 1.0

    failed_reconstruction = {
        key: value.clone() if torch.is_tensor(value) else value
        for key, value in local.items()
    }
    failed_reconstruction["reconstruction_quality_features"].zero_()
    baseline, closed = _forward(system, batch, failed_reconstruction, "public")
    assert torch.equal(closed["ground_logits"], baseline["ground_logits"])
    assert torch.equal(closed["decision_logits"], baseline["decision_logits"])


def test_v182_frozen_source_roundtrip_excludes_quality_gate_parameters():
    system, _, _ = _fixture()
    source = v182_source_state(system)
    assert source
    assert all(
        not any(fragment in name for fragment in V182_GATE_PARAMETER_FRAGMENTS)
        for name in source
    )
    before = {name: value.clone() for name, value in source.items()}
    with torch.no_grad():
        for name, parameter in system.named_parameters():
            if name in source:
                parameter.add_(1.0)
    report = load_frozen_v182_source(system, before)
    assert report["complete"] is True
    restored = v182_source_state(system)
    assert all(torch.equal(before[name], restored[name]) for name in before)


def test_v182_phase_a_is_wired_into_the_audited_trainer_contract():
    trainer = (
        Path(__file__).resolve().parents[2]
        / "scripts"
        / "train_mtu3d_ptv3_pretrained_ranker_fusion_v44.py"
    ).read_text(encoding="utf-8")
    assert '"objectnav_v182_source"' in trainer
    assert "configure_v182_source_training(system)" in trainer
    assert 'if args.fusion_mode == "objectnav_v182_source"' in trainer
    assert '"raw" if args.fusion_mode == "objectnav_v182_source"' in trainer
    assert "cache_contains_shared_task_logits" in trainer
    assert "v182_dynamic_layer34_source_audit" in trainer
    assert 'adapter_filename = "best_source_v182.pt"' in trainer
    assert '"objectnav_v182_gate"' in trainer
    assert "load_frozen_v182_source(" in trainer
    assert "configure_v182_gate_training(system)" in trainer
    assert 'adapter_filename = "best_adapter_v182.pt"' in trainer
    assert (
        '"objectnav_v80", "objectnav_v100", "objectnav_v182_source"'
        in trainer
    )
    assert 'and args.fusion_mode not in {' in trainer
    assert '"objectnav_v182_source", "objectnav_v182_gate"' in trainer
    assert 'if args.fusion_mode == "objectnav_v182_source"' in trainer
    assert 'if best_key is None or current_key > best_key:' in trainer
