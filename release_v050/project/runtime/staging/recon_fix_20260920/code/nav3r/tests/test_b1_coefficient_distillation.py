"""CPU unit tests for the pure-math parts of the B1 coefficient-distillation test."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import b1_coefficient_distillation_v182b as b1  # noqa: E402


def toy_tail(weight):
    def tail(q):
        logits = (q @ weight).sum(dim=-1, keepdim=False)[None]  # 1 x N
        return {"ground_logits": logits, "decision_logits": torch.zeros(1, 2)}

    return tail


def listwise(targets):
    def loss(logits):
        valid = targets["ground_candidate_mask"].bool()
        positive = targets["ground_mask"].bool() & valid
        return (torch.logsumexp(logits.masked_fill(~valid, -torch.inf), -1) - torch.logsumexp(logits.masked_fill(~positive, -torch.inf), -1)).mean()

    return loss


def test_orthonormal_basis_rank_and_span():
    torch.manual_seed(0)
    raw = torch.randn(32, 4)
    raw = torch.cat([raw, raw[:, :1] * 2.0], dim=1)  # one dependent column
    basis, rank, singular = b1.orthonormal_basis(raw)
    assert rank == 4 and basis.shape == (32, 4)
    assert torch.allclose(basis.T @ basis, torch.eye(4), atol=1e-5)
    projected = basis @ (basis.T @ raw)
    assert torch.allclose(projected, raw, atol=1e-4)


def test_oracle_stays_in_span_and_cap_and_improves():
    torch.manual_seed(1)
    n, hidden, k = 6, 16, 3
    q3 = torch.randn(n, hidden)
    weight = torch.randn(hidden, 1)
    basis = torch.linalg.qr(torch.randn(hidden, k))[0]
    mask = torch.ones(n, 1)
    mask[0, 0] = 0.0  # candidate 0 owns no points
    ground_mask = torch.zeros(1, n, dtype=torch.bool)
    ground_mask[0, 3] = True
    targets = {"ground_mask": ground_mask, "ground_candidate_mask": torch.ones(1, n, dtype=torch.bool)}
    eps = 0.03 * float(q3.norm())
    for optimizer in ("projected_normalized_gd", "adam"):
        result = b1.optimise_oracle(tail=toy_tail(weight), q3=q3, mask=mask, basis=basis, eps=eps, steps=30, step_fraction=0.2, optimizer=optimizer, loss_fn=listwise(targets))
        delta = result["delta"]
        assert delta.shape == (n, hidden)
        assert float(delta[0].abs().max()) == 0.0
        assert float(delta.norm()) <= eps * 1.0001
        assert torch.allclose(delta, (delta @ basis) @ basis.T, atol=1e-5)
        assert result["selected_nll"] <= result["initial_nll"]
        assert result["selected_nll"] < result["initial_nll"] - 1e-6
        assert result["coefficients"].shape == (n, k)
        assert float(result["coefficients"][0].abs().max()) == 0.0
    full = b1.optimise_oracle(tail=toy_tail(weight), q3=q3, mask=mask, basis=None, eps=eps, steps=30, step_fraction=0.2, optimizer="projected_normalized_gd", loss_fn=listwise(targets))
    assert full["coefficients"].shape == (n, hidden)
    assert full["selected_nll"] <= result["selected_nll"] + 1e-6  # unconstrained is at least as good on this toy


def test_zero_write_retained_when_nothing_improves():
    n, hidden = 4, 8
    q3 = torch.randn(n, hidden)
    basis = torch.linalg.qr(torch.randn(hidden, 2))[0]
    mask = torch.ones(n, 1)
    targets = {"ground_mask": torch.tensor([[True, False, False, False]]), "ground_candidate_mask": torch.ones(1, n, dtype=torch.bool)}

    def flat_tail(q):
        return {"ground_logits": torch.zeros(1, n) + 0.0 * q.sum(), "decision_logits": torch.zeros(1, 2)}

    result = b1.optimise_oracle(tail=flat_tail, q3=q3, mask=mask, basis=basis, eps=1.0, steps=5, step_fraction=0.2, optimizer="projected_normalized_gd", loss_fn=listwise(targets))
    assert result["selected_step"] == 0 and float(result["delta"].abs().max()) == 0.0


def test_cap_write_scales_down_only():
    delta = torch.ones(3, 4)
    mask = torch.tensor([[1.0], [0.0], [1.0]])
    capped, norm, scale = b1.cap_write(delta, mask, eps=1.0)
    assert math.isclose(norm, math.sqrt(8.0), rel_tol=1e-6)
    assert math.isclose(float(capped.norm()), 1.0, rel_tol=1e-6) and scale < 1.0
    assert float(capped[1].abs().max()) == 0.0
    small, _, scale2 = b1.cap_write(delta * 0.01, mask, eps=1.0)
    assert scale2 == 1.0 and torch.allclose(small, delta * 0.01 * mask)


def test_bootstrap_ratio_and_recovery():
    num = {"a": 2.0, "b": 1.0, "c": 3.0}
    den = {"a": 4.0, "b": 2.0, "c": 6.0}
    out = b1.bootstrap_ratio(num, den, replicates=2000, seed=1)
    assert math.isclose(out["estimate"], 0.5)
    assert math.isclose(out["ci95_low"], 0.5, abs_tol=1e-9) and math.isclose(out["ci95_high"], 0.5, abs_tol=1e-9)
    records = []
    for scene, (b, o, p) in {"s1": (0, 1, 1), "s2": (0, 1, 0), "s3": (1, 1, 1), "s4": (0, 1, 1)}.items():
        records.append({"scene": scene, "arms": {"baseline": {"class_ground_correct": b}, "oracle_span9": {"class_ground_correct": o}}, "predictor_arms": {"pred_span9": {"42": {"class_ground_correct": p}}}})
    rec = b1.recovery(records, "pred_span9", "oracle_span9", seed_key="42", replicates=500, seed=3)
    assert math.isclose(rec["estimate"], 2.0 / 3.0)
    assert rec["ci95_low"] <= rec["estimate"] <= rec["ci95_high"]


def _summary(r9, r32, gain, ci_low_pred32=1.0):
    return {
        "all": {
            "recovery": {
                "pred_span9": {"median": {"estimate": r9, "ci95_low": r9 - 0.1, "ci95_high": r9 + 0.1}, "median_seed": "42"},
                "pred_span32": {"median": {"estimate": r32, "ci95_low": r32 - 0.1, "ci95_high": r32 + 0.1}, "median_seed": "42"},
            },
            "arms": {},
            "deltas": {
                "oracle_span32_minus_oracle_span9": {"class_ground_correct": {"delta_pp": {"estimate": gain, "ci95_low": gain - 2, "ci95_high": gain + 2}}},
                "pred_span32_minus_baseline": {"per_seed": {"42": {"delta_vs_baseline": {"class_ground_correct": {"delta_pp": {"estimate": 5.0, "ci95_low": ci_low_pred32, "ci95_high": 9.0}}}}}},
            },
        }
    }


def test_decision_rule_branches():
    keep = b1.apply_decision_rule(_summary(0.45, 0.2, 15.0), primary_subset="all", recovery_threshold=0.30, gain_minimum_pp=10.0)
    assert keep["verdict"] == "keep_rank_8" and keep["fragile"] is False
    fragile = b1.apply_decision_rule(_summary(0.35, 0.2, 15.0), primary_subset="all", recovery_threshold=0.30, gain_minimum_pp=10.0)
    assert fragile["verdict"] == "keep_rank_8" and fragile["fragile"] is True
    propose = b1.apply_decision_rule(_summary(0.1, 0.4, 12.0), primary_subset="all", recovery_threshold=0.30, gain_minimum_pp=10.0)
    assert propose["verdict"] == "propose_rank_increase_method_change_to_lead"
    not_supported = b1.apply_decision_rule(_summary(0.1, 0.4, 5.0), primary_subset="all", recovery_threshold=0.30, gain_minimum_pp=10.0)
    assert not_supported["verdict"] == "rank_increase_not_supported"
    not_supported2 = b1.apply_decision_rule(_summary(0.1, 0.2, 15.0), primary_subset="all", recovery_threshold=0.30, gain_minimum_pp=10.0)
    assert not_supported2["verdict"] == "rank_increase_not_supported"
    missing = b1.apply_decision_rule({"all": {}}, primary_subset="all", recovery_threshold=0.30, gain_minimum_pp=10.0)
    assert missing["verdict"] == "rank_increase_not_supported" and "n/a" in missing["reason"]


def test_smoke_subsample_round_robin_and_holdout():
    rows = [{"scene_id": s, "decision_index": i, "episode_identity_sha256": "e" + s} for s in ("b", "a", "c") for i in range(5)]
    picked = b1.smoke_subsample(rows, 4)
    assert [r["scene_id"] for r in picked] == ["a", "b", "c", "a"]
    assert len({(r["scene_id"], r["decision_index"]) for r in picked}) == 4
    assert b1.smoke_subsample(rows, 4) == picked  # deterministic
    assert len({r["decision_index"] for r in b1.smoke_subsample(rows, 15)}) == 5
    holdout = b1.inner_holdout_scenes(["s%02d" % i for i in range(20)], 5)
    assert len(holdout) == 5 and holdout == sorted(holdout)
    assert b1.inner_holdout_scenes(["s%02d" % i for i in range(20)], 5) == holdout


def test_read_split_file_rejects_overlap(tmp_path: Path):
    good = tmp_path / "good.json"
    good.write_text(json.dumps({"training_scenes": ["a", "b"], "selection_scenes": ["c"], "confirmation_scenes": ["d"]}))
    split = b1.read_split_file(good)
    assert split["counts"] == {"training_scenes": 2, "selection_scenes": 1, "confirmation_scenes": 1}
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"training_scenes": ["a", "b"], "selection_scenes": ["b"], "confirmation_scenes": ["d"]}))
    with pytest.raises(ValueError):
        b1.read_split_file(bad)


def test_pinned_parameters_round_trip_through_json():
    args = b1.parse_args([
        "--project-root", ".", "--stage2-checkpoint", "x", "--sonata-checkpoint", "x", "--source-checkpoint", "x", "--gate-checkpoint", "x",
        "--label", "x", "--cache-root", "x", "--scene-split-file", "x", "--preregistration", "x", "--output-dir", ".", "--tag", "seed777",
    ])
    pinned = b1.pinned_parameters(args)
    assert json.loads(json.dumps(pinned)) == pinned
    assert pinned["write_norm_fraction"] == 0.03 and pinned["oracle_steps"] == 30 and pinned["predictor_seeds"] == [42, 123, 777]


def test_batched_oracles_match_single_span_runs():
    torch.manual_seed(5)
    n, hidden = 7, 12
    q3 = torch.randn(n, hidden)
    weight = torch.randn(hidden, 1)
    mask = torch.ones(n, 1)
    mask[2, 0] = 0.0
    ground_mask = torch.zeros(1, n, dtype=torch.bool)
    ground_mask[0, 4] = True
    targets = {"ground_mask": ground_mask, "ground_candidate_mask": torch.ones(1, n, dtype=torch.bool)}
    bases = [torch.linalg.qr(torch.randn(hidden, 3))[0], torch.linalg.qr(torch.randn(hidden, 2))[0], None]
    eps = 0.05 * float(q3.norm())

    def batched_tail(stacked):  # [B, N, H] -> [B, N]
        return {"ground_logits": (stacked @ weight).squeeze(-1)}

    batched = b1.optimise_oracles(tail=batched_tail, q3=q3, mask=mask, bases=bases, eps=eps, steps=12, step_fraction=0.2, optimizer="projected_normalized_gd", loss_fn=listwise(targets))
    for basis, result in zip(bases, batched):
        single = b1.optimise_oracle(tail=lambda q: batched_tail(q[None]), q3=q3, mask=mask, basis=basis, eps=eps, steps=12, step_fraction=0.2, optimizer="projected_normalized_gd", loss_fn=listwise(targets))
        assert torch.allclose(single["delta"], result["delta"], atol=1e-5)
        assert single["selected_step"] == result["selected_step"]
        assert math.isclose(single["selected_nll"], result["selected_nll"], rel_tol=1e-5)
        assert float(result["delta"][2].abs().max()) == 0.0


class _ToyLayer(torch.nn.Module):
    """Per-token map (no cross-token mixing) with the real layer's call signature."""

    def __init__(self, weight):
        super().__init__()
        self.weight = weight

    def forward(self, query, input_dict, pairwise_locs, *, nav3r_pre_spatial_hook=None, nav3r_layer_index=None, nav3r_point_memory=None):
        assert input_dict["query"][1].shape == query.shape[:2] and pairwise_locs.shape[:3] == (query.shape[0], query.shape[1], query.shape[1])
        return torch.tanh(query @ self.weight)


class _ToyHead(torch.nn.Module):
    def __init__(self, vector):
        super().__init__()
        self.vector = vector

    def forward(self, q4, masks):
        return (q4 @ self.vector).masked_fill(~masks, -float("inf"))


def _toy_nav(hidden):
    torch.manual_seed(11)
    nav = torch.nn.Module()
    nav.unified_encoder = torch.nn.Module()
    nav.unified_encoder.unified_encoder = torch.nn.ModuleList([torch.nn.Identity(), torch.nn.Identity(), torch.nn.Identity(), _ToyLayer(torch.randn(hidden, hidden) * 0.3)])
    nav.heads = ["ground", "decision"]
    nav.ground_head = _ToyHead(torch.randn(hidden))
    nav.decision_head = lambda q4, masks: q4.mean(dim=1)[:, :2]
    return nav


def _toy_item(nav, n, hidden, target):
    q3 = torch.randn(n, hidden)
    mask = torch.ones(n, 1)
    mask[-1, 0] = 0.0
    query_pad = torch.ones(1, n, dtype=torch.bool)
    ground_mask = torch.zeros(1, n, dtype=torch.bool)
    ground_mask[0, target] = True
    state = {"input_dict": {"query": (torch.zeros(1, n, hidden), torch.zeros(1, n, dtype=torch.bool), torch.zeros(1, n, hidden)), "mv": [torch.randn(1, 3 + n % 2, hidden), torch.zeros(1, 3 + n % 2, dtype=torch.bool), None]}, "pairwise_locs": torch.randn(1, n, n, 5), "q3": q3[None]}
    baseline = b1.tail_forward(nav, state, q3[None], query_pad)
    return {"q3": q3, "mask": mask, "eps": 0.05 * float(q3.norm()), "state": state, "query_pad_masks": query_pad, "targets": {"ground_mask": ground_mask, "ground_candidate_mask": torch.ones(1, n, dtype=torch.bool)}, "baseline": baseline, "record": {"identity": f"toy{n}"}}


def test_row_batched_oracles_match_single_row_runs():
    hidden = 10
    nav = _toy_nav(hidden)
    items = [_toy_item(nav, 5, hidden, 2), _toy_item(nav, 8, hidden, 6), _toy_item(nav, 6, hidden, 0)]
    bases = [torch.linalg.qr(torch.randn(hidden, 3))[0], None]

    def loss_fn(logits, targets):
        return listwise(targets)(logits)

    batched = b1.optimise_oracles_rows(nav=nav, items=items, bases=bases, steps=10, step_fraction=0.2, optimizer="projected_normalized_gd", loss_fn=loss_fn)
    assert len(batched) == 3 and all(len(row) == 2 for row in batched)
    for item, row in zip(items, batched):
        for basis, result in zip(bases, row):
            single = b1.optimise_oracle(tail=lambda q, it=item: b1.tail_forward(nav, it["state"], q[None], it["query_pad_masks"], heads=("ground",)), q3=item["q3"], mask=item["mask"], basis=basis, eps=item["eps"], steps=10, step_fraction=0.2, optimizer="projected_normalized_gd", loss_fn=lambda logits, it=item: loss_fn(logits, it["targets"]))
            assert torch.allclose(single["delta"], result["delta"], atol=1e-5)
            assert single["selected_step"] == result["selected_step"]
            assert math.isclose(single["selected_nll"], result["selected_nll"], rel_tol=1e-5)
            assert result["batched_step0_max_abs_deviation"] <= 1e-5
            assert float(result["delta"][-1].abs().max()) == 0.0
            assert result["write_norm"] <= item["eps"] * 1.0001


def test_collate_rows_pads_with_inert_masks():
    hidden = 4
    nav = _toy_nav(hidden)
    items = [_toy_item(nav, 3, hidden, 0), _toy_item(nav, 5, hidden, 1)]
    collated, query_pad, n_max = b1.collate_rows(items, 2)
    assert n_max == 5 and query_pad.shape == (4, 5)
    assert query_pad[0].tolist() == [True, True, True, False, False] and query_pad[3].all()
    feat, mask, pos = collated["input_dict"]["mv"]
    assert isinstance(collated["input_dict"]["query"], tuple) and isinstance(collated["input_dict"]["mv"], list)
    assert feat.shape[0] == 4 and mask.dtype == torch.bool and pos is None
    assert bool(mask[0, -1]) or feat.shape[1] == items[0]["state"]["input_dict"]["mv"][0].shape[1]
    assert collated["pairwise_locs"].shape == (4, 5, 5, 5)
    assert torch.equal(collated["input_dict"]["query"][1][1, :3], items[0]["state"]["input_dict"]["query"][1][0]) and bool(collated["input_dict"]["query"][1][1, 3:].all())


def test_scale_write_to_cap_and_recovery_pairs():
    delta = torch.ones(3, 4) * 0.01
    mask = torch.tensor([[1.0], [0.0], [1.0]])
    scaled, norm, scale = b1.scale_write_to_cap(delta, mask, eps=2.0)
    assert math.isclose(float(scaled.norm()), 2.0, rel_tol=1e-6) and scale > 1.0 and float(scaled[1].abs().max()) == 0.0
    zero, norm0, scale0 = b1.scale_write_to_cap(torch.zeros(3, 4), mask, eps=2.0)
    assert norm0 == 0.0 and float(zero.abs().max()) == 0.0
    for arm, _, _ in b1.ALL_PREDICTOR_ARMS:
        assert arm in b1.RECOVERY_PAIRS
    assert b1.RECOVERY_PAIRS["pred_span32" + b1.SCALED_SUFFIX] == "oracle_span32"
    assert b1.RECOVERY_PAIRS["mean_coef_span9" + b1.SCALED_SUFFIX] == "oracle_span9"
