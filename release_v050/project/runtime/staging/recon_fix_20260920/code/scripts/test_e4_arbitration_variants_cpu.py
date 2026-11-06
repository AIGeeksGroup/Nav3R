#!/usr/bin/env python3
"""CPU unit tests for the E4 arbitration-variant readout (--extra-arbitration-variants).

Usage: python test_e4_arbitration_variants_cpu.py --project-root S [--original-evaluator PATH]

* the ``object_only`` variant is derived from the REAL v183 module's per-row
  masks and equals ``~early & ~changed & online_choose_object`` (== deployed
  accept AND object active) on a synthetic batch covering every rule branch;
  frontier-active rows always keep the baseline Ground, decision logits are the
  baseline tensor itself;
* CLI validation (unknown variant, aggregate mode, order-preserving dedupe);
* ``summarize_subset`` of the refactored evaluator is JSON-identical to the
  original evaluator's on synthetic records (when --original-evaluator is given);
* ``summarize_variant_subset`` / seed-variant aggregate / Markdown sections;
* ``verify_preregistration`` refuses a variant the preregistration does not pin
  in the confirmatory role and records it in the exploratory role.
No GPU, no caches, no checkpoints are touched.
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def fake_metrics(rng: random.Random, *, ground: int | None = None, action: int | None = None) -> dict:
    g = rng.randint(0, 1) if ground is None else ground
    a = rng.randint(0, 1) if action is None else action
    return {
        "class_ground_correct": g, "global_ground_correct": g & rng.randint(0, 1), "class_ground_prediction": rng.randint(0, 9),
        "action_correct": a, "candidate_correct": a, "candidate_prediction": rng.randint(0, 9),
        "online_decision_prediction": rng.randint(0, 1), "online_decision_correct": rng.randint(0, 1),
        "nll": rng.uniform(0.5, 5.0), "mrr": rng.choice([1.0, 0.5, 0.333, 0.25]),
        "decision_argmax_agrees_baseline": rng.randint(0, 1), "decision_logits_exact_baseline": True,
        "ground_logits_exact_baseline": bool(rng.randint(0, 1)), "ground_max_abs_delta_vs_baseline": rng.uniform(0, 2),
    }


def fake_records(rng: random.Random, n: int = 120, scenes: int = 6, *, variant: str | None = None) -> list[dict]:
    records = []
    for i in range(n):
        index = rng.randint(0, 20)
        branches = {b: fake_metrics(rng) for b in ("baseline", "point_raw", "point_public", "point_deployed_v183")}
        accepted = index >= 4 and rng.random() < 0.6
        choose_object = rng.random() < 0.6
        r = {
            "identity": f"ep{i % 17}:{index}", "scene": f"scene{i % scenes}", "episode": f"ep{i % 17}",
            "decision_index": index, "decision_bucket": "0_to_3" if index <= 3 else ("4_to_11" if index <= 11 else "12_plus"),
            "eligible": index >= 4, "teacher_class": rng.choice(["object", "frontier"]), "object_category": "chair",
            "candidate_count": 8, "object_candidate_count": 3, "positive_count": 1, "branches": branches,
            "v183": {"accept_point_branch": accepted, "online_choose_object": choose_object, "active_top2_margin": rng.uniform(0, 1),
                     "early_forced_frontier": index <= 3, "point_decision_prediction_changed": False, "frontier_margin_safe": True,
                     "frontier_margin_threshold": 0.025},
            "gate_audit_public": {"active_candidate_count": 3, "nonzero_candidate_count": 3, "mean_abs_gate": 0.1, "mean_reconstruction_quality": 0.5,
                                  "max_abs_source_delta": 1.0, "max_abs_public_delta": 0.5},
            "gate_audit_raw": {"active_candidate_count": 3, "max_abs_source_delta": 1.0, "max_abs_public_delta": 0.5},
            "layer3_write_raw": {"relative_write_norm_mean": 1.0, "relative_write_norm_max": 2.0, "written_candidate_count": 3},
            "layer3_write_public": {"relative_write_norm_mean": 0.5, "relative_write_norm_max": 1.0, "written_candidate_count": 3},
            "checks": {"fresh_baseline_exact_cached": True, "ptv3_zero_raw_exact_baseline": True, "ptv3_zero_public_exact_baseline": True,
                       "ptv3_zero_exact_baseline": True, "zero_gate_public_exact_baseline": True, "deployed_decision_logits_exact_baseline": True,
                       "deployed_ground_exact_baseline_when_rejected": True, "deployed_ground_exact_public_when_accepted": True},
        }
        b, d = branches["baseline"], branches["point_deployed_v183"]
        r["rescue"] = int(not b["action_correct"] and d["action_correct"])
        r["harm"] = int(b["action_correct"] and not d["action_correct"])
        r["ground_rescue"] = int(not b["class_ground_correct"] and d["class_ground_correct"])
        r["ground_harm"] = int(b["class_ground_correct"] and not d["class_ground_correct"])
        if variant:
            v_accept = accepted and choose_object
            vm = copy.deepcopy(d) if v_accept else copy.deepcopy(b)
            r["variants"] = {variant: {
                "accept_point_branch": v_accept, "accept_differs_from_deployed": v_accept != accepted, "branch": vm,
                "rescue": int(not b["action_correct"] and vm["action_correct"]), "harm": int(b["action_correct"] and not vm["action_correct"]),
                "ground_rescue": int(not b["class_ground_correct"] and vm["class_ground_correct"]),
                "ground_harm": int(b["class_ground_correct"] and not vm["class_ground_correct"]),
                "checks": {k: True for k in ("decision_logits_exact_baseline", "ground_exact_baseline_when_rejected", "ground_exact_public_when_accepted",
                                             "accept_implies_deployed_accept", "ground_exact_baseline_when_frontier_active")},
            }}
        records.append(r)
    return records


def test_variant_rule(e4) -> dict:
    import torch
    from nav3r.integration.mtu3d_ptv3_active_class_safe_v183 import (
        V183_FRONTIER_MARGIN_THRESHOLD,
        V183_LAST_FORCED_FRONTIER_DECISION_INDEX,
        apply_v183_active_class_safe_arbitration,
    )

    torch.manual_seed(0)
    n_candidates = 6
    # candidates 0..2 objects, 3..5 frontiers; every row valid
    is_object = torch.tensor([[True, True, True, False, False, False]])
    valid = torch.ones(1, n_candidates, dtype=torch.bool)
    batch = {"query_pad_masks": valid, "real_obj_pad_masks": is_object}
    cases = []
    # (decision_index, frontier_prob_high (=> frontier active), frontier margin big, point decision changed)
    for index in (0, 3, 4, 9):
        for frontier_active in (False, True):
            for margin_big in (False, True):
                for changed in (False, True):
                    cases.append((index, frontier_active, margin_big, changed))
    stats = {"cases": 0, "accepted_variant": 0, "accepted_deployed": 0, "differ": 0}
    for index, frontier_active, margin_big, changed in cases:
        frontier_logit = 2.0 if frontier_active else -2.0
        baseline_decision = torch.tensor([[frontier_logit, 0.0]])
        ground = torch.randn(1, n_candidates)
        # control the active-class margin: frontier class = 3..5, object class = 0..2
        cls = slice(3, 6) if frontier_active else slice(0, 3)
        ground[0, cls] = torch.tensor([0.0, -1.0, -2.0]) if margin_big else torch.tensor([0.0, -0.001, -2.0])
        baseline = {"ground_logits": ground, "decision_logits": baseline_decision}
        point_decision = torch.tensor([[-frontier_logit, 0.0]]) if changed else baseline_decision.clone()
        point = {"ground_logits": ground + torch.randn(1, n_candidates), "decision_logits": point_decision}
        deployed = apply_v183_active_class_safe_arbitration(batch=batch, baseline_output=baseline, point_output=point, decision_index=index)
        variant = e4.apply_arbitration_variant("object_only", baseline=baseline, point_output=point, deployed_output=deployed)
        dep_accept = bool(deployed["nav3r_v183_accept_point_branch"].item())
        choose_object = bool(deployed["nav3r_v183_online_choose_object"].item())
        early = bool(deployed["nav3r_v183_early_forced_frontier"].item())
        dec_changed = bool(deployed["nav3r_v183_point_decision_prediction_changed"].item())
        v_accept = bool(variant["nav3r_variant_accept_point_branch"].item())
        expected = (not early) and (not dec_changed) and choose_object
        assert v_accept == expected, (index, frontier_active, margin_big, changed, v_accept, expected)
        assert v_accept == (dep_accept and choose_object)
        assert early == (index <= V183_LAST_FORCED_FRONTIER_DECISION_INDEX)
        assert dec_changed == changed
        if index > V183_LAST_FORCED_FRONTIER_DECISION_INDEX:
            assert choose_object == (not frontier_active)
        if v_accept:
            assert torch.equal(variant["ground_logits"], point["ground_logits"])
        else:
            assert torch.equal(variant["ground_logits"], baseline["ground_logits"])
        if not choose_object:
            assert torch.equal(variant["ground_logits"], baseline["ground_logits"]), "frontier-active rows must keep the baseline Ground"
        assert variant["decision_logits"] is baseline["decision_logits"]
        assert torch.equal(variant["og3d_logits"], variant["ground_logits"])
        assert variant["nav3r_variant_name"] == "object_only"
        # the only rows where the variant differs from deployed: late frontier-active margin-safe decisions
        if v_accept != dep_accept:
            assert dep_accept and not v_accept and frontier_active and not early and not changed
            assert float(deployed["nav3r_v183_active_top2_margin"].item()) >= V183_FRONTIER_MARGIN_THRESHOLD
            stats["differ"] += 1
        stats["cases"] += 1
        stats["accepted_variant"] += int(v_accept)
        stats["accepted_deployed"] += int(dep_accept)
    assert stats["differ"] > 0 and stats["accepted_variant"] > 0 and stats["accepted_variant"] < stats["accepted_deployed"]
    try:
        e4.apply_arbitration_variant("nope", baseline=baseline, point_output=point, deployed_output=deployed)
    except ValueError:
        pass
    else:
        raise AssertionError("unknown variant accepted")
    return stats


def test_cli(e4) -> dict:
    base = ["--project-root", ".", "--label", "x", "--cache-root", ".", "--scenes", "a", "--gate-checkpoint", "g", "--output", "o.json", "--dry-run"]
    args = e4.parse_args(base)
    assert args.extra_arbitration_variants == []
    args = e4.parse_args(base + ["--extra-arbitration-variants", "object_only, object_only,"])
    assert args.extra_arbitration_variants == ["object_only"]
    for bad in (base + ["--extra-arbitration-variants", "frontier_only"],
                ["--aggregate-seed-outputs", "a.json", "--output", "o.json", "--extra-arbitration-variants", "object_only"]):
        try:
            e4.parse_args(bad)
        except SystemExit as error:
            assert error.code == 2
        else:
            raise AssertionError(f"accepted {bad}")
    help_text = argparse.ArgumentParser(description=e4.__doc__).format_help()  # smoke: docstring renders
    assert help_text
    return {"ok": True}


def test_summaries(e4, original) -> dict:
    rng = random.Random(20260919)
    records = fake_records(rng, variant="object_only")
    out = {}
    if original is not None:
        plain = copy.deepcopy(records)
        for r in plain:
            r.pop("variants")
        for name, items in e4.subset_filters(plain).items():
            a = json.dumps(original.summarize_subset(items, replicates=2000, seed=7), sort_keys=True)
            b = json.dumps(e4.summarize_subset(items, replicates=2000, seed=7), sort_keys=True)
            assert a == b, f"summarize_subset drift on subset {name}"
        out["summarize_subset_identical_to_original_on_synthetic_records"] = True
        assert json.dumps(original.subset_filters(plain), sort_keys=True) == json.dumps(e4.subset_filters(plain), sort_keys=True)
    for name, items in e4.subset_filters(records).items():
        summary = e4.summarize_variant_subset(items, "object_only", replicates=2000, seed=7)
        if not items:
            assert "deltas" not in summary
            continue
        rh = summary["rescue_harm"]
        assert rh["net_rescue"] == rh["rescue"] - rh["harm"] == sum(r["variants"]["object_only"]["rescue"] - r["variants"]["object_only"]["harm"] for r in items)
        assert summary["deltas"]["object_only_minus_baseline"]["net_rescue_count"]["estimate"] == rh["net_rescue"]
        assert summary["arbitration"]["accepted_count"] == sum(int(r["variants"]["object_only"]["accept_point_branch"]) for r in items)
        assert summary["arbitration"]["accepted_count"] <= sum(int(r["v183"]["accept_point_branch"]) for r in items)
        assert set(summary["checks"]) == {f"{k}_rate" for k in e4.VARIANT_CHECKS}
        assert set(summary["branch"]) == set(e4.branch_summary([items[0]["branches"]["baseline"]]))
        # rows where the variant accepted have the deployed metrics: zero delta vs deployed on those rows
        accepted_rows = [r for r in items if r["variants"]["object_only"]["accept_point_branch"]]
        if accepted_rows:
            d = e4.paired_delta_block(accepted_rows, lambda r: r["variants"]["object_only"]["branch"], lambda r: r["branches"]["point_deployed_v183"], replicates=500, seed=1)
            assert d["net_rescue_count"]["estimate"] == 0.0 and d["nll"]["estimate"] == 0.0
    # Markdown with and without the variants block
    subsets = {n: e4.summarize_subset(i, replicates=500, seed=1) for n, i in e4.subset_filters(records).items()}
    result = {
        "schema": e4.E4_SCHEMA, "role": e4.ROLE_EXPLORATORY, "created_utc": "t", "confirmatory": False, "timing": {"fresh_baseline_check": "x"},
        "checkpoints": {}, "data": {"counts": {"rows": len(records), "scenes": 6, "eligible_rows": 1}}, "minimum_decision_index": 4,
        "scene_split": {}, "preregistration": None, "thresholds_source": "default_not_preregistered", "bootstrap": {"replicates": 500, "seed": 1},
        "subsets": subsets, "integrity": {"frozen_mtu3d_state_unchanged": True, "adapter_state_unchanged": True},
        "verdict": e4.evaluate_thresholds({"subsets": subsets}, e4.DEFAULT_THRESHOLDS),
    }
    md_plain = e4.markdown_report(result)
    assert "Arbitration variants" not in md_plain
    result["variants"] = {"object_only": {
        "definition": dict(e4.ARBITRATION_VARIANTS["object_only"]), "status": e4.VARIANT_STATUS, "preregistered_in_variant_list": False,
        "variant_decision_rule": None, "subsets": {n: e4.summarize_variant_subset(i, "object_only", replicates=500, seed=1) for n, i in e4.subset_filters(records).items()},
    }}
    md = e4.markdown_report(result)
    assert "## Arbitration variants (EXPLORATORY" in md and "### variant `object_only`" in md
    # everything before the variants section is the plain report
    head = md.split("\n## Arbitration variants")[0]
    head_lines = [line for line in head.split("\n") if not line.startswith("- arbitration variants (EXPLORATORY")]
    assert len(head_lines) == len(head.split("\n")) - 1, "the header must carry exactly one variant bullet"
    assert "\n".join(head_lines) == md_plain, "the deployed part of the Markdown must be unchanged"
    out["markdown_ok"] = True
    # seed aggregate summary
    payload_blocks = {}
    for seed, shift in (("42", 0), ("123", 3), ("777", -2)):
        recs = fake_records(random.Random(int(seed)), variant="object_only")
        block = {"preregistered_in_variant_list": True, "variant_decision_rule": "r",
                 "subsets": {n: e4.summarize_variant_subset(i, "object_only", replicates=500, seed=1) for n, i in e4.subset_filters(recs).items()}}
        payload_blocks[f"/p/{seed}.json"] = ({"object_only": block}, seed)
    entries = [{"path": p, "seed": s, "identity_sha256": f"id{s}"} for p, (_, s) in payload_blocks.items()]
    variant_rows = {p: {n: e4.seed_variant_entry(n, b) for n, b in blocks.items()} for p, (blocks, _) in payload_blocks.items()}
    agg = e4.summarize_seed_variants(entries, variant_rows, preregistered_variants=["object_only"])
    ranked = agg["per_variant"]["object_only"]["seeds_ranked_by_variant_net_rescue"]
    assert [r["net_rescue"] for r in ranked] == sorted(r["net_rescue"] for r in ranked)
    assert agg["per_variant"]["object_only"]["median_seed_by_variant_net_rescue"] == ranked[1]
    assert agg["affects_preregistered_verdict_or_selected_seed"] is False
    assert e4.summarize_seed_variants(entries, {p: {} for p in variant_rows}, preregistered_variants=None) is None
    out["aggregate_ok"] = True
    return out


def test_preregistration_pinning(e4, project_root: Path) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        scene_source = {"scene_list_sha256": "abc"}
        base_payload = {
            "schema": e4.PREREGISTRATION_SCHEMA, "evaluator_sha256": e4.sha256_file(Path(e4.__file__)), "teacher_label_sha256": "L",
            "scene_list": scene_source, "cache_root": str(tmp_path.resolve()), "minimum_decision_index": 4, "maximum_decisions_per_scene": 0,
            "bootstrap": {"replicates": 10, "seed": 1}, "code_sha256": e4.code_sha256_map(project_root),
            "seed_checkpoints": {"s1": {"gate_checkpoint": {"sha256": "G1"}}}, "created_before_confirmation_evaluation": True,
            "thresholds": e4.DEFAULT_THRESHOLDS,
        }
        checkpoints_report = {"source_checkpoint": None, "gate_checkpoint": {"sha256": "G1", "training_report": {"sha256": None}}}

        def run(payload, variants, role):
            path = tmp_path / f"prereg_{len(list(tmp_path.iterdir()))}.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            args = SimpleNamespace(preregistration=path, project_root=project_root, cache_root=tmp_path, minimum_decision_index=4,
                                   maximum_decisions_per_scene=0, bootstrap_replicates=10, seed=1, extra_arbitration_variants=variants)
            return e4.verify_preregistration(args, label_sha256="L", scene_source=scene_source, checkpoints_report=checkpoints_report, role=role)

        # old-style preregistration (no variant field), no variants requested: block absent
        r = run(base_payload, [], e4.ROLE_CONFIRMATORY)
        assert r["verified"] and "arbitration_variants" not in r
        # variant requested, not pinned, confirmatory -> refused
        try:
            run(base_payload, ["object_only"], e4.ROLE_CONFIRMATORY)
        except RuntimeError as error:
            assert "not pinned" in str(error)
        else:
            raise AssertionError("unpinned variant accepted in the confirmatory role")
        # same, exploratory -> recorded
        r = run(base_payload, ["object_only"], e4.ROLE_EXPLORATORY)
        assert r["arbitration_variants"] == {"requested": ["object_only"], "preregistered": [], "not_preregistered": ["object_only"], "enforced": False, "variant_decision_rule": None}
        # pinned -> accepted in the confirmatory role, rule text carried
        pinned = dict(base_payload, extra_arbitration_variants=["object_only"], variant_decision_rule="adopt if X")
        r = run(pinned, ["object_only"], e4.ROLE_CONFIRMATORY)
        assert r["arbitration_variants"]["not_preregistered"] == [] and r["arbitration_variants"]["enforced"] is True
        assert r["arbitration_variants"]["variant_decision_rule"] == "adopt if X"
        # pinned but not requested: still recorded (so the lead sees the pin), nothing refused
        r = run(pinned, [], e4.ROLE_CONFIRMATORY)
        assert r["arbitration_variants"]["requested"] == [] and r["arbitration_variants"]["preregistered"] == ["object_only"]
    return {"ok": True}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--original-evaluator", type=Path, default=None, help="copy of the pre-change evaluator for the summarize_subset equivalence test")
    args = parser.parse_args()
    root = args.project_root.resolve()
    sys.path[:0] = [str(root), str(root / "third_party" / "MTU3D")]
    e4 = load_module(root / "scripts" / "evaluate_v182b_offline_gate.py", "e4_under_test")
    original = load_module(args.original_evaluator, "e4_original") if args.original_evaluator else None
    report = {
        "evaluator_sha256": e4.sha256_file(root / "scripts" / "evaluate_v182b_offline_gate.py"),
        "original_evaluator_sha256": None if original is None else e4.sha256_file(args.original_evaluator),
        "variant_rule": test_variant_rule(e4),
        "cli": test_cli(e4),
        "summaries": test_summaries(e4, original),
        "preregistration_pinning": test_preregistration_pinning(e4, root),
    }
    print(json.dumps(report, indent=2))
    print("ALL PASSED")


if __name__ == "__main__":
    main()
