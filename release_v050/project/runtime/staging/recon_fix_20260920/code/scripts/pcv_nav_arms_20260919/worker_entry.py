"""pcv nav-arm worker wrapper: Exp 0 oracle ceiling and Exp 3 PTv3 rerank, without rewriting a file.

WHY AN IN-MEMORY PATCH AND NOT A CLI FLAG ON THE WORKER.  scripts/mtu3d_objectnav_worker.py is a
pre-existing file that the COMPLETED E5X panel byte-pins (package_config.json code_sha256
a069b5dd...) and that the standing remote rule forbids modifying.  Adding --oracle-object-candidate
to it on disk would invalidate those pins and break the re-verifiability of finished artifacts.  So
the arms are built exactly the way E5X built its arms: the worker source is sha-pinned, its text is
mutated in memory at four anchors that must each occur EXACTLY once, and the result is exec'd.  The
flags therefore arrive as NAV3R_PCV_ARM / NAV3R_PCV_ARM_SPEC (written by run_panel.py from
package_config.json) instead of argv, and the cheating gate --allow-oracle-cheating-arm arrives as
NAV3R_PCV_ALLOW_ORACLE_CHEATING_ARM=1, which run_panel.py sets only for an arm whose package says
oracle=true AND whose package says allow_oracle_cheating_arm=true.  The exact patched text is
written to <run>/patched_worker_source.py so any reviewer can diff it against the pinned source.

ARMS
  oracle_object   *** CHEATING UPPER BOUND -- NEVER A RESULT ***
                  policy mtu3d_baseline (pure bare MTU3D, no point branch at all).  When the bare
                  active class is object, the Ground argmax is replaced by the object candidate
                  nearest (Euclidean, HM3D world frame) to any TRUE goal instance of the target
                  category, if one lies within --oracle-radius-m (1.0 m); otherwise the bare choice
                  is kept.  Frontier decisions, the object/frontier Decision and the STOP logic are
                  untouched and asserted bitwise unchanged on every decision.  It reads official
                  goal coordinates at decision time, so every record and every audit row carries
                  oracle=true and official_goal_coordinates_passed_to_policy=true.
  rerank          Ground logits += mix_delta(bare, scorer, lambda, mix_scale) on the OBJECT
                  candidates of object-class decisions only, where mix_delta is IMPORTED FROM the
                  offline harness (pcv_eval_understanding_v1.py) so that the lambda validated by
                  `pcv_eval_understanding_v1.py lambda` is exactly the lambda that runs online.
                  Under mix_scale=standardized that delta is lambda * sigma * z(scorer) with sigma
                  = std of the bare Ground logits over the scored candidates; the earlier version
                  of this arm omitted sigma and therefore ran at lambda/sigma (sigma median 2.74 on
                  the E7 states, i.e. ~2.7x weaker than validated).
                  The substrate is the v182b bare adapter with its layer3->4 write
                  forced to zero (WriteControl), which E5X measured to reproduce E1 bare StopSR
                  exactly (0.46970 on 66) -- it is present only because it is what builds the
                  candidate-local PTv3 memory the scorer reads.  Before the rerank, the published
                  MTU3D logits are asserted BITWISE equal to the native bare baseline.
  rerank_zero     the same code path with the scorer forced to zero; must reproduce bare bitwise.
  bare_rerun      the same substrate with no rerank at all (identity control vs the E1 records).

Nothing here reads teacher labels or navigation outcomes.  Only the oracle arm reads goal
coordinates, and only through the explicit request field the runner adds under its own gate.
"""
import hashlib
import json
import os
import sys
from pathlib import Path


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as s:
        for b in iter(lambda: s.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


P = Path(__file__).resolve().parent
CFG = json.loads((P / "package_config.json").read_text())
C = Path(CFG["code_root"])
source = C / "scripts/mtu3d_objectnav_worker.py"
assert _sha(source) == CFG["code_sha256"]["scripts/mtu3d_objectnav_worker.py"], "worker source pin mismatch"
WRITE_CONTROL = Path(CFG["write_control"]["path"])
assert _sha(WRITE_CONTROL) == CFG["write_control"]["sha256"], "write_control pin mismatch"
HARNESS = C / "scripts/pcv_eval_understanding_v1.py"
assert _sha(HARNESS) == CFG["code_sha256"]["scripts/pcv_eval_understanding_v1.py"], "harness pin mismatch"

ARM = os.environ["NAV3R_PCV_ARM"]
SPEC = json.loads(os.environ["NAV3R_PCV_ARM_SPEC"])
assert SPEC == CFG["arms"][ARM] and SPEC["runs"] is True, "arm spec does not match the package"
ORACLE = bool(SPEC["oracle"])
if ORACLE:
    # the cheating gate: the package AND the environment must both say so, explicitly
    assert CFG["allow_oracle_cheating_arm"] is True, "package does not allow the oracle cheating arm"
    assert os.environ.get("NAV3R_PCV_ALLOW_ORACLE_CHEATING_ARM") == "1", \
        "an oracle arm requires NAV3R_PCV_ALLOW_ORACLE_CHEATING_ARM=1 (--allow-oracle-cheating-arm)"
    assert CFG["confirmatory"] is False and CFG["cheating_upper_bound"] is True
sys.path.insert(0, str(C))
sys.path.insert(0, str(C / "scripts"))
sys.path.insert(0, str(WRITE_CONTROL.parent))
sys.path.insert(0, str(P))
text = source.read_text()

# --------------------------------------------------------------------------- #
# anchor 1: setup, right before the runner is installed
# --------------------------------------------------------------------------- #
setup = "    model.stage2_runner = stage2_runner\n"
assert text.count(setup) == 1
text = text.replace(setup, '''    import hashlib as pcv_hashlib
    import numpy as pcv_numpy
    from writeoff_control import WriteControl
    from pcv_eval_understanding_v1 import (build_features, mix_delta, mix_sigma, scorer_from_spec,
                                           MIX_SCALES)
    pcv_spec = json.loads(os.environ["NAV3R_PCV_ARM_SPEC"])
    pcv_oracle = bool(pcv_spec["oracle"])
    pcv_rerank = bool(pcv_spec["rerank"])
    pcv_scorer_zero = bool(pcv_spec["scorer_zero"])
    pcv_lambda = float(pcv_spec["rerank_lambda"] or 0.0)   # None on the non-rerank arms
    pcv_mix_scale = str(pcv_spec["mix_scale"])
    assert pcv_mix_scale in MIX_SCALES, pcv_mix_scale
    pcv_radius = float(pcv_spec["oracle_radius_m"])
    pcv_oracle_only_when_bare_wrong = bool(pcv_spec["oracle_only_when_bare_wrong"])
    pcv_min_decision = int(pcv_spec["minimum_object_decision_index"])
    assert args.task_adapter is None and task_adapter is None and not calibration
    assert not args.capture_training_cache
    if pcv_oracle:
        # the cheating ceiling runs on the pure bare policy: no point branch exists at all
        assert args.policy == "mtu3d_baseline" and system is None and not pcv_rerank
        assert os.environ.get("NAV3R_PCV_ALLOW_ORACLE_CHEATING_ARM") == "1"
    if pcv_spec["point_substrate"]:
        assert args.policy == "nav3r_zplusm_mtu3d" and system is not None
        assert args.allow_v182b_bare_adapter and adapter_kind == "candidate_local_v182"
        assert not args.enable_v183_active_class_safe, "the rerank arms publish the bare Decision"
        assert v182_runtime_acceptance is not None
        assert v182_runtime_acceptance["shared_task_adapter_sha256"] is None
        assert adapter_payload.get("reference_frame") == "bare_mtu3d"
        assert args.candidate_local_control_mode == pcv_spec["point_control"]
    else:
        assert args.policy == "mtu3d_baseline" and system is None
    pcv_write_control = WriteControl(system, disabled=True) if pcv_spec["point_substrate"] else None
    pcv_scorer, pcv_scorer_provenance = None, {"source": None}
    pcv_scorer_needs_context = False
    pcv_scorer_spec = dict(mtu3d_feature_source="mv_seg_fts", ptv3_pooling="masked_mean")
    if pcv_rerank:
        pcv_scorer_spec.update({k: v for k, v in (pcv_spec["scorer"] or {}).items()
                                if k in ("mtu3d_feature_source", "ptv3_pooling") and v})
        if (pcv_spec["scorer"] or {}).get("adapter") == "taska_loader":
            # the harness's cache-side feature path is unused under this adapter; keep it on the
            # zero-forward source so build_features stays cheap and never raises
            pcv_scorer_spec["mtu3d_feature_source"] = "mv_seg_fts"
        if not pcv_scorer_zero:
            pcv_scorer, pcv_scorer_provenance = scorer_from_spec(pcv_spec["scorer"])
            pcv_scorer_needs_context = bool(pcv_scorer_provenance.get("needs_context"))
            if not pcv_scorer_needs_context:
                pcv_scorer_spec["mtu3d_feature_source"] = pcv_scorer_provenance["resolved_mtu3d_feature_source"]
                pcv_scorer_spec["ptv3_pooling"] = pcv_scorer_provenance["resolved_ptv3_pooling"]
    pcv_parameters = list(model.pq3d_stage1.parameters()) + list(model.pq3d_stage2.parameters())
    if system is not None:
        pcv_parameters += list(system.parameters())
    pcv_versions = [p._version for p in pcv_parameters]
    pcv_goal_instances = None
    pcv_local_memory = None
    pcv_fused_batch = None
''' + setup)

# --------------------------------------------------------------------------- #
# anchor 2: clone the native bare baseline before anything can touch it
# --------------------------------------------------------------------------- #
anchor = '        if task_adapter is not None:\n            baseline = task_adapter.apply('
assert text.count(anchor) == 1
text = text.replace(anchor, '''        pcv_native_ground = baseline["ground_logits"].detach().clone()
        pcv_native_decision = baseline["decision_logits"].detach().clone()
        pcv_local_memory = None
        pcv_fused_batch = None
        assert task_adapter is None and args.task_adapter is None
''' + anchor)

# --------------------------------------------------------------------------- #
# anchor 3: inside the fusion branch, after the candidate-local memory exists
# --------------------------------------------------------------------------- #
anchor = '            if args.enable_v183_active_class_safe:\n                output = apply_v183_active_class_safe_arbitration('
assert text.count(anchor) == 1
text = text.replace(anchor, '''            pcv_fused_batch = fused_batch
            pcv_local_memory = locals().get("local_memory")
            if pcv_local_memory is None and pcv_rerank:
                # The fast path forward_public_from_point_cache never materialises the
                # candidate-local memory, so the rerank arm builds the same frozen structure
                # itself (identical call to the slow path's, gate_mode="public").
                pcv_local_memory = system.prepare_local_memory(
                    fused_batch, point_cache, gate_mode="public"
                )
''' + anchor)

# --------------------------------------------------------------------------- #
# anchor 4: bind the oracle goal instances the runner passed for THIS episode
# --------------------------------------------------------------------------- #
anchor = '            current_goal_category = str(request.get("goal_category", ""))\n'
assert text.count(anchor) == 1
text = text.replace(anchor, anchor + '''            pcv_goal_instances = request.get("pcv_oracle_goal_instance_positions_world")
            if pcv_oracle:
                assert pcv_goal_instances, (
                    "oracle arm: the runner passed no goal instances; is NAV3R_PCV_ARM set for the "
                    "runner entry as well?")
            else:
                assert pcv_goal_instances is None, "a non-oracle arm must never receive goal coordinates"
''')

# --------------------------------------------------------------------------- #
# anchor 5: apply the arm, assert the invariants, append one audit row
# --------------------------------------------------------------------------- #
end = '        output["_nav3r_agent_frame_output"] = False\n'
assert text.count(end) == 1
text = text.replace(end, '''        assert task_adapter is None and args.task_adapter is None
        assert torch.equal(baseline["ground_logits"], pcv_native_ground)
        assert torch.equal(baseline["decision_logits"], pcv_native_decision)
        assert all(p._version == v and p.grad is None for p, v in zip(pcv_parameters, pcv_versions))
        assert not torch.is_grad_enabled()
        if pcv_write_control is not None:
            assert pcv_write_control.max_applied == 0.0, "the layer3->4 write was not zeroed"
        # The substrate that the arm modifies must itself be the exact native bare MTU3D output.
        assert torch.equal(output["ground_logits"], pcv_native_ground), "substrate is not bare"
        assert torch.equal(output["decision_logits"], pcv_native_decision), "Decision is not bare"
        assert torch.equal(output["og3d_logits"], output["ground_logits"])
        pcv_published_before = output["og3d_logits"].detach().clone()
        pcv_valid = official_world_batch["query_pad_masks"][0].bool()
        pcv_real = official_world_batch["real_obj_pad_masks"][0].bool()
        # The DEPLOYED object subset is real_obj_pad_masks ALONE (third_party/MTU3D/hm3d-online/
        # data_utils.py:652 and :671), and that is also the mask the offline ceiling reads out of
        # the records.  Using `valid & real` here instead would let data_utils pick a real-but-
        # invalid candidate that this arm never scored, so the two would silently disagree.  We
        # therefore use `real` and ASSERT that it is a subset of `valid`, which is what makes the
        # two definitions identical in practice (verified on every smoke decision).
        assert not bool((pcv_real & (~pcv_valid)).any()), \
            "a real object candidate is marked invalid; the deployed object subset and the scored "\
            "subset would differ"
        pcv_object_mask = pcv_real
        pcv_frontier_mask = ~pcv_real
        pcv_object_ids = torch.nonzero(pcv_object_mask).flatten()
        # objects-first invariant: a GLOBAL object index equals its index inside the object subset,
        # which is what makes this arm's bare_object_argmax comparable to the record's
        # selected_object_index (an index into the object subset).
        assert int(pcv_object_ids.numel()) == 0 or bool(
            torch.equal(pcv_object_ids, torch.arange(int(pcv_object_ids.numel()),
                                                     device=pcv_object_ids.device))
        ), "object candidates are not the first S indices"
        # The world positions the oracle reads must be the ones data_utils records, or the offline
        # ceiling computed from the records does not describe this arm.
        assert torch.equal(output["query_locs"], official_world_batch["query_locs"]), \
            "the published query_locs are not the official world batch's"
        pcv_world_xyz = official_world_batch["query_locs"][0][:, [0, 2, 1]].detach().float().cpu()
        pcv_world_sha = pcv_hashlib.sha256(
            pcv_numpy.asarray(pcv_world_xyz.numpy().tolist(), dtype="float64").tobytes()
        ).hexdigest()
        pcv_frontier_probability = float(
            pcv_native_decision.softmax(dim=-1).detach().cpu()[0][0].item()
        )
        # Replica of the DEPLOYED object/frontier branch (third_party/MTU3D/hm3d-online/
        # data_utils.py:665-672 and nav3r/integration/mtu3d_ptv3_ground_score_residual_v161.py:70).
        pcv_active_object = bool(
            int(pcv_object_ids.numel()) > 0
            and (
                (pcv_frontier_probability <= 0.5 and int(current_decision_index) > pcv_min_decision)
                or int(pcv_frontier_mask.sum()) == 0
            )
        )
        pcv_bare_pick = None
        if int(pcv_object_ids.numel()) > 0:
            pcv_bare_pick = int(pcv_object_ids[
                int(torch.argmax(pcv_published_before[0][pcv_object_mask]).item())
            ].item())
        pcv_applied = False
        pcv_oracle_distance_m = None
        pcv_oracle_bare_distance_m = None
        pcv_oracle_suppressed = False
        pcv_oracle_pick = None
        pcv_scorer_candidates = 0
        pcv_sigma = None
        pcv_sigma_fallback = None
        pcv_delta_max_abs = 0.0
        if pcv_active_object and pcv_oracle:
            # CHEATING: official goal-instance centers, HM3D world frame [x, y, z].  The cached
            # candidate boxes are MTU3D [x, z, y] (mtu3d_ptv3_bridge.py:71-73), so world = [0, 2, 1].
            pcv_world = pcv_world_xyz
            pcv_goals = torch.as_tensor(pcv_goal_instances, dtype=torch.float32).reshape(-1, 3)
            pcv_distances = torch.cdist(pcv_world[pcv_object_ids.cpu()], pcv_goals).min(dim=1).values
            pcv_best = int(torch.argmin(pcv_distances).item())
            pcv_oracle_distance_m = float(pcv_distances[pcv_best].item())
            # the distance of the BARE pick, so the record-side ceiling can be reproduced exactly
            if pcv_bare_pick is not None:
                pcv_oracle_bare_distance_m = float(pcv_distances[
                    int((pcv_object_ids == pcv_bare_pick).nonzero().flatten()[0].item())
                ].item())
            pcv_oracle_suppressed = bool(
                pcv_oracle_only_when_bare_wrong
                and pcv_oracle_bare_distance_m is not None
                and pcv_oracle_bare_distance_m <= pcv_radius
            )
            if pcv_oracle_distance_m <= pcv_radius and not pcv_oracle_suppressed:
                pcv_oracle_pick = int(pcv_object_ids[pcv_best].item())
                pcv_bump = float(pcv_published_before[0][pcv_valid].max().item()) + 1.0
                pcv_new = pcv_published_before.clone()
                pcv_new[0, pcv_oracle_pick] = pcv_bump
                output["ground_logits"] = pcv_new
                output["og3d_logits"] = pcv_new
                pcv_applied = True
        if pcv_active_object and pcv_rerank:
            pcv_ids = pcv_object_ids.cpu().numpy()
            pcv_scorer_candidates = int(pcv_ids.size)
            assert pcv_local_memory is not None, "the rerank arm has no candidate-local memory"
            assert pcv_fused_batch is not None, "the rerank arm has no PTv3-aligned batch"
            # ptv3_query_locs exists only on the FUSED batch, and online the frozen prompt
            # activation lives in the stage-2 output, not in the batch; the cached payloads the
            # offline harness reads carry both inside `batch`, which is why resolve() searches
            # batch -> local_memory -> baseline.  --scorer-zero runs this identical path so the
            # control covers feature extraction as well as the tensor arithmetic.
            pcv_context = None
            if pcv_scorer_needs_context:
                # Task A's scorer builds its own block matrix from the raw per-decision objects.
                # Online the frozen prompt activation lives in the stage-2 output and the PTv3
                # locs on the fused batch, so both are folded into one batch view; and
                # mtu3d_query_features is ALREADY in the stage-2 output (query3d_vle.py:211), so
                # the per-candidate 768-D query state costs nothing extra here.
                pcv_ctx_batch = dict(pcv_fused_batch)
                for pcv_k in ("mtu3d_goal_tokens", "mtu3d_goal_valid", "query_scores"):
                    if pcv_k not in pcv_ctx_batch and pcv_k in baseline:
                        pcv_ctx_batch[pcv_k] = baseline[pcv_k]
                assert "mtu3d_query_features" in baseline, \
                    "the frozen stage-2 output has no mtu3d_query_features"
                pcv_context = dict(
                    state_key=f"{current_episode_identity}:{int(current_decision_index)}",
                    batch=pcv_ctx_batch, local_memory=pcv_local_memory,
                    baseline_ground_logits=pcv_native_ground,
                    baseline_decision_logits=pcv_native_decision,
                    decision_index=int(current_decision_index),
                    mtu3d_query_features=baseline["mtu3d_query_features"].detach().float(),
                )
            pcv_features = build_features(
                {"batch": pcv_fused_batch, "local_memory": pcv_local_memory, "baseline": baseline},
                pcv_ids,
                mtu3d_source=pcv_scorer_spec["mtu3d_feature_source"],
                pooling=pcv_scorer_spec["ptv3_pooling"],
                context=pcv_context,
            )
            pcv_bare_over_ids = pcv_numpy.asarray(
                pcv_published_before[0][pcv_object_ids].detach().float().cpu().numpy(),
                dtype="float64")
            pcv_sigma, pcv_sigma_fallback = mix_sigma(pcv_bare_over_ids, pcv_mix_scale)
            if pcv_scorer_zero or pcv_scorer is None:
                pcv_delta = pcv_numpy.zeros(pcv_ids.size, dtype="float64")
            else:
                # *** mix_delta is the OFFLINE harness's own function. ***  Adding
                # lambda * z(scorer) to the RAW logits, as this arm used to, silently ran at
                # lambda / sigma -- with sigma ~ 2.7 on these states, ~2.7x weaker than the lambda
                # that `pcv_eval_understanding_v1.py lambda` validated.
                pcv_delta = mix_delta(
                    pcv_bare_over_ids,
                    pcv_numpy.asarray(pcv_scorer(pcv_features), dtype="float64").reshape(-1),
                    pcv_lambda, pcv_mix_scale)
            pcv_delta_max_abs = float(pcv_numpy.abs(pcv_delta).max()) if pcv_delta.size else 0.0
            pcv_new = pcv_published_before.clone()
            pcv_new[0, pcv_object_ids] = pcv_new[0, pcv_object_ids] + torch.as_tensor(
                pcv_delta, dtype=pcv_new.dtype, device=pcv_new.device
            )
            output["ground_logits"] = pcv_new
            output["og3d_logits"] = pcv_new
            pcv_applied = True
        pcv_final = output["og3d_logits"]
        # Hard invariants of BOTH arms, checked on every single decision.
        assert torch.equal(output["decision_logits"], pcv_native_decision), "Decision was modified"
        assert torch.equal(output["ground_logits"], pcv_final)
        assert torch.equal(pcv_final[0][pcv_frontier_mask], pcv_published_before[0][pcv_frontier_mask]), \\
            "frontier candidate logits were modified"
        if pcv_scorer_zero or not (pcv_oracle or pcv_rerank):
            assert torch.equal(pcv_final, pcv_native_ground), "the control arm is not bitwise bare"
        if not pcv_active_object:
            assert torch.equal(pcv_final, pcv_native_ground), "a non-object decision was modified"
        pcv_new_pick = None
        if int(pcv_object_ids.numel()) > 0:
            pcv_new_pick = int(pcv_object_ids[
                int(torch.argmax(pcv_final[0][pcv_object_mask]).item())
            ].item())
        if pcv_oracle_pick is not None:
            assert pcv_new_pick == pcv_oracle_pick, "the oracle pick did not become the argmax"
        pcv_audit = dict(
            schema="nav3r-pcv-nav-arm-audit/v1", arm=os.environ["NAV3R_PCV_ARM"],
            oracle=bool(pcv_oracle), cheating_upper_bound=bool(pcv_oracle),
            confirmatory=False, exploratory=True,
            identity_sha256=current_episode_identity, decision_index=int(current_decision_index),
            goal_category=current_goal_category, scene_id=current_scene_id,
            task_adapter_absent=True, baseline_exact_native=True,
            decision_exact_native=bool(torch.equal(output["decision_logits"], pcv_native_decision)),
            frontier_logits_unchanged=True, frozen_versions_unchanged=True, no_gradient_graph=True,
            active_class_object=bool(pcv_active_object),
            frontier_probability=pcv_frontier_probability,
            object_candidate_count=int(pcv_object_ids.numel()),
            frontier_candidate_count=int(pcv_frontier_mask.sum().item()),
            applied=bool(pcv_applied),
            bare_object_argmax=pcv_bare_pick, final_object_argmax=pcv_new_pick,
            object_argmax_changed=(None if pcv_bare_pick is None else bool(pcv_new_pick != pcv_bare_pick)),
            ground_exact_native=bool(torch.equal(pcv_final, pcv_native_ground)),
            ground_max_abs_delta=float((pcv_final - pcv_native_ground).abs().max().item()),
            oracle_goal_instance_count=(None if not pcv_oracle else int(len(pcv_goal_instances))),
            oracle_nearest_distance_m=pcv_oracle_distance_m, oracle_radius_m=pcv_radius,
            oracle_bare_distance_m=pcv_oracle_bare_distance_m,
            oracle_only_when_bare_wrong=bool(pcv_oracle_only_when_bare_wrong),
            oracle_suppressed_because_bare_already_right=bool(pcv_oracle_suppressed),
            oracle_pick=pcv_oracle_pick,
            # The offline ceiling recomputes these from the record's
            # details.candidate_locs_habitat_world_xyz + candidate_real_object_mask and must
            # reproduce them exactly (pcv_oracle_ceiling_offline_v1.py --cross-check-package).
            candidate_world_xyz_sha256=pcv_world_sha,
            candidate_count=int(pcv_valid.numel()),
            rerank=bool(pcv_rerank), rerank_lambda=(pcv_lambda if pcv_rerank else None),
            mix_scale=pcv_mix_scale, rerank_sigma=pcv_sigma,
            rerank_sigma_fallback=pcv_sigma_fallback,
            rerank_delta_max_abs=float(pcv_delta_max_abs),
            scorer_zero=bool(pcv_scorer_zero),
            scorer_sha256=(pcv_scorer_provenance.get("checkpoint_sha256") if pcv_rerank else None),
            scorer_module_sha256=(pcv_scorer_provenance.get("module_sha256") if pcv_rerank else None),
            scorer_source=(pcv_scorer_provenance.get("source") if pcv_rerank else None),
            scorer_numbers_meaningless=bool(pcv_scorer_provenance.get("numbers_meaningless", False)),
            scorer_candidates=pcv_scorer_candidates,
            scorer_feature_spec=(dict(pcv_scorer_spec) if pcv_rerank else None),
            point_substrate=bool(pcv_spec["point_substrate"]),
            write_observation=(pcv_write_control.snapshot() if pcv_write_control is not None else None),
            teacher_labels_used=False, navigation_outcomes_used=False,
            goal_coordinates_used=bool(pcv_oracle), v132_anywhere=False,
        )
        with open(os.environ["NAV3R_PCV_AUDIT_PATH"], "a") as pcv_file:
            pcv_file.write(json.dumps(pcv_audit) + "\\n")
''' + end)

# --------------------------------------------------------------------------- #
# Truthful provenance stamps.  The worker emits goal_coordinates_used=False in 13 payloads and
# advertises goal_coordinates_supported=False in its ready message.  Under the oracle arm those
# statements are false, and a stale False inside an oracle record is exactly how such records
# silently contaminate a later honest comparison, so every one of them becomes arm-dependent.
# Under every non-oracle arm the expression evaluates to False, i.e. the semantics are unchanged.
ORACLE_EXPR = '__import__("json").loads(__import__("os").environ["NAV3R_PCV_ARM_SPEC"])["oracle"]'
used = '"goal_coordinates_used": False,'
assert text.count(used) == CFG["anchor_counts"]["worker_goal_coordinates_used"], text.count(used)
text = text.replace(used, f'"goal_coordinates_used": {ORACLE_EXPR},')
supported = '"goal_coordinates_supported": False,'
assert text.count(supported) == CFG["anchor_counts"]["worker_goal_coordinates_supported"]
text = text.replace(supported, f'"goal_coordinates_supported": {ORACLE_EXPR},')

dump = os.environ.get("NAV3R_PCV_PATCHED_SOURCE_PATH")
if dump:
    Path(dump).write_text(text)
exec(compile(text, str(source), "exec"), dict(__name__="__main__", __file__=str(source)))
