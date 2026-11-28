"""Labeler v3.2 (2026-10-07, build-und) = label_v3_1.py (sha 90817a0f...) with ONE change: the per-frame render / record
depth agreement uses a depth-buffer-quantisation-aware per-pixel tolerance instead of a flat 1 mm.
  With the habitat-sim default near plane (0.01 m) a 24-bit depth buffer resolves about z^2 / (near * 2^24), i.e. ~1 mm
  at 13 m; the runner's plain scene and the labeler's annotated semantic scene can then differ by 1-2 mm at far range
  (formal run chunk0020: 0.99753 of the pixels within 1 mm, max |d| 2.02 mm at 13.08 m, rgb mean |d| 0.0011, same view).
  The flat 1 mm dates from the v2 protocol (near 0.5 m: step ~3 um).  v3.2 rule per pixel:
      match = |d| <= 1e-3 + 2 * z^2 / (near * 2^24)  and  |d| <= 0.02 m (hard cap),  z = recorded depth,
      near = the instantiated depth sensor's read-back near plane (asserted 0.01 +- 1e-6);
  the frame passes when >= 0.999 of its pixels match (DEPTH_MATCH_FRACTION unchanged).  The old flat-1 mm fraction is
  still logged per frame.  Everything else (point join incl. its 1 mm ray / depth test, rules, outputs) is unchanged;
  config = package_config_v1_2.json.
--- label_v3_1.py docstring ---
Labeler v3.1 (2026-10-07, build-und) = label_v3.py (sha ac0c1a17...) + three fixes / guards, nothing else changed:
  (a) the semantic simulator ALWAYS carries the RGB sensor: habitat-sim sets sim_cfg.requires_textures only when a COLOR
      sensor exists (habitat_sim/simulator.py _sanitize_config) and HM3D semantic ids come from textures, so a
      depth+semantic-only simulator renders semantic id 0 everywhere (seen in gt_cloud_v2 --sim-mode single, lead smoke
      smoke64_g6_lead1).  label_v3 itself always used rgb=True; make_v3(rgb=False) is now refused;
  (b) hard guard per state: the semantic scene has objects and >= 5 % of the semantic pixels rendered so far in the
      episode are non-zero (fails the job; never silently labels everything as background);
  (c) reads package_config_v1_1.json (same semantic config / v2 pins as v1).
--- label_v3.py docstring ---
Labeler v3 (2026-10-07, build-und; reports/redo_20261007/recipes/recipe_und.md R2) for one UND route run directory.

Independent evaluation-side replay, run AFTER the route (habitat39 env, one GPU); never imported by the policy.
= the v2 long-history labeler (v2/source/evaluate_long_history.py, PINNED, loaded by path: target_ids, render_pose,
point_labels, score_candidates; v2/source/long_history_support.select_rows) with exactly two changes:

  (1) DEPTH: the semantic simulator keeps habitat-sim's default depth clip planes (near 0.01 / far 1000) - the route's
      depth sensor (depthspin fix).  The v2 make() set depth near 0.5 / far 5.0, which are render CLIP planes: geometry
      < 0.5 m vanished (walls see-through, the semantic sensor - default planes - still showed the wall) and > 5 m read 0.
      v3 reads the instantiated planes back and fails closed unless they are the defaults.  RGB / semantic unchanged.
  (2) FRAMES: no _rgbd.npz copy; the frames seen up to a decision are the prefix observed_frame_count of the run's
      observed_frames_manifest/<identity>.jsonl (every frame of every worker request, v2 record_views semantics); each
      frame file is sha256-checked against the manifest and its v2 key recomputed.

Unchanged rules: slot states = first natural decision per 50-action slot (select_rows); every frame re-rendered at its
recorded pose must agree with the recorded depth within 1 mm on >= 99.9 % of pixels; support points are joined to the
recorded RGB-D rays (exact legacy MTU3D linspace projection, 1 mm ray / depth consistency) and take the semantic id of that
pixel; a candidate is POSITIVE when it has >= 50 joined points and ONE official target instance holds > 50 % of them;
the target is OBSERVED when any frame seen so far shows >= 231 pixels of one target instance.

Added (reporting only, never used to select anything): per-candidate target shares so every purity rule can be recomputed
(primary = single-instance > 0.5 as v2; sensitivities any-target-instance >= 0.5 / >= 0.6), and the observed flag
restricted to MTU3D decision-input frames (recipe open question 6).
Usage: python label_v3_2.py RUN_DIR [--max-rows N] [--out-name semantic_evaluation_v3_2]
"""
import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
P = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("und_support", str(P / "und_support.py"))
und_support = sys.modules.get("und_support") or importlib.util.module_from_spec(_spec)
if "und_support" not in sys.modules:
    sys.modules["und_support"] = und_support
    _spec.loader.exec_module(und_support)

RESULT_SCHEMA = "nav3r-und-semantic-gt/v3.2"
SEMANTIC_NONZERO_MIN = 0.05
CONFIG_NAME = "package_config_v1_2.json"
V2_ARMS = ("baseline", "correct_deployed", "correct_raw_v182")
OBSERVED_PIXELS = 231
MIN_SUPPORT = 50
DEPTH_MATCH_FRACTION = 0.999
DEPTH_NEAR_EXPECTED = 0.01
DEPTH_HARD_CAP_M = 0.02
DEPTH_BUFFER_BITS = 24


def depth_tolerance(z, near):
    """per-pixel tolerance: 1 mm + 2 depth-buffer quantisation steps z^2 / (near * 2^24) at the recorded depth z."""
    z = np.asarray(z, dtype=np.float64)
    return 1e-3 + 2.0 * z * z / (float(near) * float(2 ** DEPTH_BUFFER_BITS))
EXPECTED_RECORD = dict(sensor_resolution=[640, 360], sensor_hfov_degrees=42.0, sensor_height_m=1.31, depth_range_m=[0.01, 1000.0])


def json_write(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False))
    os.replace(temp, path)


def cfg():
    return json.loads((P / CONFIG_NAME).read_text(encoding="utf-8"))


def v2_modules():
    c = cfg()
    mods = und_support.load_v2(und_support.V2_LABELER_MODULES, v2_root=Path(c["v2_root"]), pins=c["v2_module_sha256"])
    return mods["evaluate_long_history"], mods["long_history_support"], mods["prepare_and_probe_semantics"]


def semantic_config():
    c = cfg()
    path = Path(c["und"]["semantic_scene_config"])
    if not path.is_file():
        raise FileNotFoundError(f"v2 semantic scene dataset config missing (never created here): {path}")
    assert und_support.sha(path) == c["und"]["semantic_scene_config_sha256"], "semantic scene config drifted"
    return path


def check_record_sensor(rec):
    for k, v in EXPECTED_RECORD.items():
        got = rec.get(k)
        if isinstance(v, list):
            assert [float(x) for x in got] == [float(x) for x in v], (k, got, v)
        else:
            assert abs(float(got) - float(v)) < 1e-9, (k, got, v)
    proto = rec.get("nav3r_protocol") or {}
    assert proto.get("depth_sensor_clip_planes") == "habitat_sim_default", proto


def sensor_planes(sim, uuid):
    spec = sim.get_agent(0)._sensors[uuid].specification()
    return float(spec.near), float(spec.far)


def make_v3(scene, config, rec, *, rgb=True):
    """v2 prepare_and_probe_semantics.make(scene, config, semantic=True) WITHOUT the depth near/far override.
    v3.1: the RGB sensor is mandatory (it makes habitat-sim load the textures that carry the HM3D semantic ids)."""
    import habitat_sim as h
    if not rgb:
        raise ValueError("a semantic simulator without a COLOR sensor renders semantic id 0 (requires_textures=False)")
    check_record_sensor(rec)
    cfg = h.SimulatorConfiguration()
    cfg.scene_id = str(scene)
    cfg.gpu_device_id = 0
    cfg.enable_physics = False
    cfg.allow_sliding = False
    cfg.scene_dataset_config_file = str(config)
    specs = []
    sensors = ([("rgb", h.SensorType.COLOR)] if rgb else []) + [("depth", h.SensorType.DEPTH), ("semantic", h.SensorType.SEMANTIC)]
    for name, typ in sensors:
        s = h.CameraSensorSpec()
        s.uuid = name
        s.sensor_type = typ
        s.sensor_subtype = h.SensorSubType.PINHOLE
        s.resolution = [int(v) for v in rec["sensor_resolution"]]
        s.position = [0.0, float(rec["sensor_height_m"]), 0.0]
        s.hfov = float(rec["sensor_hfov_degrees"])
        if name == "depth":
            s.normalize_depth = False  # v3: NO near/far override (habitat-sim defaults = the route's depth sensor)
        specs.append(s)
    agent = h.agent.AgentConfiguration()
    agent.sensor_specifications = specs
    sim = h.Simulator(h.Configuration(cfg, [agent]))
    if not bool(sim.config.sim_cfg.requires_textures):
        sim.close()
        raise RuntimeError("semantic simulator built without textures (requires_textures=False)")
    planes = {u: sensor_planes(sim, u) for u, _ in sensors}
    for u, (near, far) in planes.items():
        if not (near <= 0.0101 and far >= 999.0):
            sim.close()
            raise RuntimeError(f"labeler v3 sensor {u} clip planes are not the habitat-sim defaults: {near}/{far}")
    return sim, planes


def complete_records(run):
    rows = {}
    for f in sorted((run / "rollout").glob("records_*.jsonl")):
        for line in f.open():
            if not line.endswith("\n") or not line.strip():
                continue
            x = json.loads(line)
            if x.get("status") == "complete":
                assert x["identity_sha256"] not in rows, ("duplicate complete record", x["identity_sha256"])
                rows[x["identity_sha256"]] = x
    return rows


def load_rows(run):
    rows_path = run / "rollout/paired_evaluation.jsonl"
    if not rows_path.exists():
        raise FileNotFoundError(rows_path)
    rows = [json.loads(s) for s in rows_path.read_text().splitlines() if s.strip()]
    for row in rows:
        pair = row["pair"]
        assert pair["schema"] == und_support.PAIR_SCHEMA and pair["same_state"] and not pair["teacher_used_by_model"]
        assert pair["executed_arm"] == "bare" and pair["executed_equals_raw_bare_logits"] is True
        assert not pair["task_adapter_used"] and not pair["point_adapter_used"] and not pair["v183_used"]
        assert row["support"]["schema"] == und_support.SUPPORT_SCHEMA
    return rows_path, rows


def slot_rows(rows, records, select_rows):
    """v2 slot rule restricted to identities with a complete record (an interrupted episode is never labelled)."""
    kept = [r for r in rows if r["pair"]["episode_identity_sha256"] in records]
    sel = select_rows(kept)
    assert len({(r["pair"]["episode_identity_sha256"], r["pair"]["decision_index"]) for r in sel}) == len(sel)
    excluded = sorted({r["pair"]["episode_identity_sha256"] for r in rows} - set(records))
    return sel, kept, excluded


def input_key_union(kept_rows):
    """identity -> decision_index -> set of frame keys fed to MTU3D at decisions <= decision_index."""
    out = {}
    for ident in {r["pair"]["episode_identity_sha256"] for r in kept_rows}:
        rr = sorted((r for r in kept_rows if r["pair"]["episode_identity_sha256"] == ident), key=lambda r: r["pair"]["decision_index"])
        acc, per = set(), {}
        for r in rr:
            acc |= set(r["support"]["decision_input_frame_keys"])
            per[int(r["pair"]["decision_index"])] = frozenset(acc)
        out[ident] = per
    return out


def purity(candidates, targets):
    """Per-candidate shares (unknown / unmatched support points count in the total, as v2)."""
    out = []
    for c in candidates:
        total = int(c["total_support"])
        counts = {int(k): int(v) for k, v in c["instance_counts"].items()}
        single = max([counts.get(t, 0) for t in targets], default=0)
        anyt = sum(counts.get(t, 0) for t in targets)
        out.append(dict(index=int(c["index"]), total_support=total, target_single_max=single, target_any=anyt,
                        single_share=(single / total if total else 0.0), any_share=(anyt / total if total else 0.0)))
    return out


def positives_by_rule(shares):
    rules = {
        "single_gt_050": lambda s: s["total_support"] >= MIN_SUPPORT and s["target_single_max"] > s["total_support"] * 0.5,
        "any_ge_050": lambda s: s["total_support"] >= MIN_SUPPORT and s["target_any"] >= s["total_support"] * 0.5,
        "any_ge_060": lambda s: s["total_support"] >= MIN_SUPPORT and s["target_any"] >= s["total_support"] * 0.6,
    }
    return {name: [s["index"] for s in shares if fn(s)] for name, fn in rules.items()}


def bare_arm(pair, positives, observed):
    valid = np.array(pair["candidate_valid"], bool)
    real = np.array(pair["candidate_is_object"], bool)
    scores = np.array([x if x is not None else -np.inf for x in pair["bare"]["ground_logits"]])
    active = valid & real
    pred = int(np.argmax(np.where(active, scores, -np.inf))) if active.any() else -1
    hit = pred in positives
    return dict(predicted_candidate=pred, grounding_correct=bool(hit), observed_target_grounding_correct=bool(observed and hit))


def evaluate(run, *, max_rows=None, out_name="semantic_evaluation_v3_2"):
    v2, lhs, _pps = v2_modules()
    config = semantic_config()
    scene_root = Path(cfg()["und"]["semantic_scene_root"])
    rows_path, rows = load_rows(run)
    records = complete_records(run)
    sel, kept, excluded = slot_rows(rows, records, lhs.select_rows)
    if max_rows is not None:
        sel = sel[:max_rows]
    keys_upto = input_key_union(kept)
    out = run / out_name
    out.mkdir(exist_ok=False)
    labeler_sha = und_support.sha(Path(__file__))
    identity = sim = None
    frames, manifest, planes, targets, names = [], [], None, None, None
    results, audits = [], []
    started = time.time()
    for row in sel:
        pair, support = row["pair"], row["support"]
        new_id = pair["episode_identity_sha256"]
        di = int(pair["decision_index"])
        if new_id != identity:
            if sim is not None:
                sim.close()
            identity = new_id
            frames = []
            scene = row["scene_id"]
            rec = records[identity]
            assert rec["scene_id"] == scene and rec["object_category"] == row["object_category"]
            targets, names = v2.target_ids(scene, row["object_category"])
            assets = list(scene_root.glob(f"*-{scene}/{scene}.basis.glb"))
            assert len(assets) == 1, (scene, assets)
            sim, planes = make_v3(assets[0], config, rec)
            depth_near = float(planes["depth"][0])
            if abs(depth_near - DEPTH_NEAR_EXPECTED) > 1e-6:
                sim.close()
                raise RuntimeError(f"depth near plane {depth_near} != {DEPTH_NEAR_EXPECTED}")
            objmap = {o.semantic_id: o for o in sim.semantic_scene.objects if o is not None}
            if len(objmap) == 0:
                raise RuntimeError(f"semantic scene of {scene} has no objects")
            assert all(t in objmap and objmap[t].id == names[t] for t in targets), "official object-ID mismatch"
            sem_px = sem_nonzero = 0
            manifest = und_support.read_manifest(run / "observed_frames_manifest" / f"{identity}.jsonl")
        assert und_support.sha(support["support_path"]) == support["support_sha256"]
        assert und_support.sha(pair["cache_path"]) == pair["cache_sha256"]
        n_seen = int(support["observed_frame_count"])
        assert len(frames) <= n_seen <= len(manifest), (len(frames), n_seen, len(manifest))
        for m in manifest[len(frames):n_seen]:
            path = run / "observed_frames" / identity / m["file"]
            assert und_support.sha(path) == m["file_sha256"], ("observed frame changed", path)
            with np.load(path) as f:
                rgb, depth, pose, pos = f["rgb"], f["depth"], f["sensor_pose_c2w"], f["agent_position"]
            key = und_support.frame_key(pose, depth)
            assert key == m["key"], ("frame key mismatch", path)
            gt = v2.render_pose(sim, pose, pos)
            delta = np.abs(gt["depth"] - depth)
            tol = depth_tolerance(depth, depth_near)
            match = (delta <= tol) & (delta <= DEPTH_HARD_CAP_M)
            audit = dict(identity=identity[:16], frame_sha256=key, depth_fraction_within_tol=float(match.mean()),
                         depth_fraction_within_1mm=float((delta <= .001).mean()), depth_tol_max_m=float(tol.max()),
                         depth_pixels_over_hard_cap=int((delta > DEPTH_HARD_CAP_M).sum()), depth_near=depth_near,
                         depth_max_abs_delta=float(delta.max()), recorded_depth_max=float(np.max(depth)),
                         rgb_mean_abs_delta=float(np.abs(gt["rgb"][..., :3].astype(float) - rgb.astype(float)).mean()),
                         semantic_ids_count=len(np.unique(gt["semantic"])))
            if audit["depth_fraction_within_tol"] < DEPTH_MATCH_FRACTION:
                json_write(out / "alignment_failure.json", audit)
                raise ValueError("semantic replay depth mismatch")
            audits.append(audit)
            visible = max(int(np.count_nonzero(gt["semantic"] == t)) for t in targets)
            sem_px += int(gt["semantic"].size)
            sem_nonzero += int(np.count_nonzero(gt["semantic"]))
            frames.append(dict(pose=pose.copy(), depth=depth.copy(), gt_depth=gt["depth"].copy(), semantic=gt["semantic"].copy(),
                               visible=visible, key=key))
        seen = frames[:n_seen]
        sem_fraction = float(sem_nonzero) / float(max(sem_px, 1))
        if sem_fraction < SEMANTIC_NONZERO_MIN:
            json_write(out / "semantic_empty_failure.json", dict(identity=identity, decision_index=di, rendered_pixels=sem_px,
                                                                 nonzero_pixels=sem_nonzero, fraction=sem_fraction))
            raise RuntimeError(f"semantic render nearly empty ({sem_fraction:.4f} non-zero): textures / semantic mesh not loaded?")
        with np.load(support["support_path"]) as data:
            points = data["points_mtu_xzy"]
            shape = data["mask_shape"]
            mask = np.unpackbits(data["mask_packed"], axis=0)[:int(shape[0])].astype(bool)
            assert mask.shape == tuple(shape)
        labels, errors = v2.point_labels(points, seen)
        observed = any(f["visible"] >= OBSERVED_PIXELS for f in seen)
        input_keys = keys_upto[identity][di]
        observed_input_only = any(f["visible"] >= OBSERVED_PIXELS for f in seen if f["key"] in input_keys)
        current = next(f for f in seen if f["key"] == support["current_observation_key"])
        shim = dict(pair, **{arm: pair["bare"] for arm in V2_ARMS})
        positives, candidates, v2_arms = v2.score_candidates(shim, mask, labels, targets, observed)
        arms = dict(bare=bare_arm(pair, positives, observed))
        assert all(v2_arms[a]["predicted_candidate"] == arms["bare"]["predicted_candidate"] for a in V2_ARMS)
        assert all(v2_arms[a]["observed_target_grounding_correct"] == arms["bare"]["observed_target_grounding_correct"] for a in V2_ARMS)
        shares = purity(candidates, targets)
        by_rule = positives_by_rule(shares)
        assert by_rule["single_gt_050"] == positives, "purity helper disagrees with the v2 rule"
        result = dict(
            schema=RESULT_SCHEMA, identity=identity, scene=row["scene_id"], long_history=row["long_history"],
            category=row["object_category"], controller=pair["rollout_controller"], executed_arm=pair["executed_arm"],
            decision_index=di, official_target_instance_ids=sorted(targets), gt_loaded_after_predictions=True,
            observed_target=observed, observed_target_mtu3d_input_only=observed_input_only,
            current_target_visible=current["visible"] >= OBSERVED_PIXELS,
            unique_model_input_views=len(seen), mtu3d_input_views_so_far=int(len(input_keys)),
            max_target_visible_pixels=max(f["visible"] for f in seen),
            proposal_recall=bool(positives), positive_candidates=positives, candidates=candidates,
            candidate_target_shares=shares, positives_by_rule=by_rule,
            arms=arms, arms_by_rule={k: bare_arm(pair, v, observed) for k, v in by_rule.items()},
            support_match_fraction=float((labels >= 0).mean()) if len(labels) else None,
            support_match_error_max=float(errors[np.isfinite(errors)].max()) if np.isfinite(errors).any() else None,
            source_pair_sha256=pair["cache_sha256"], cache_kind=pair["cache_kind"], point_cache_available=pair["point_cache_available"],
            support_sha256=support["support_sha256"], depth_clip_planes=planes,
            semantic_nonzero_fraction_so_far=sem_fraction, semantic_scene_objects=len(objmap),
            labeler="label_v3_2.py (v2 evaluate_long_history pinned; depth = habitat-sim defaults; manifest frames; rgb mandatory; quantisation-aware depth check)",
            labeler_sha256=labeler_sha, v2_module_sha256={k: cfg()["v2_module_sha256"][k] for k in und_support.V2_LABELER_MODULES})
        json_write(out / f"{identity}_{di:04d}.json", result)
        results.append(result)
        print(json.dumps(dict(identity=identity[:10], decision=di, slot=row["long_history"]["slot"], observed=observed,
                              positives=positives, matched=result["support_match_fraction"], objects=len(candidates),
                              seconds=round(time.time() - started, 1))), flush=True)
    if sim is not None:
        sim.close()
    json_write(out / "sensor_audits.json", audits)
    json_write(out / "evaluation_complete.json", dict(
        schema="nav3r-und-semantic-gt-complete/v3.2", rows=len(results), identities=len({r["identity"] for r in results}),
        source_rows_sha256=und_support.sha(rows_path), natural_decisions=len(kept), selected_slot_states=len(slot_rows(rows, records, lhs.select_rows)[0]),
        excluded_incomplete_identities=excluded, max_rows=max_rows,
        min_depth_fraction_within_1mm=(min(a["depth_fraction_within_1mm"] for a in audits) if audits else None),
        min_depth_fraction_within_tol=(min(a["depth_fraction_within_tol"] for a in audits) if audits else None),
        max_depth_abs_delta=(max(a["depth_max_abs_delta"] for a in audits) if audits else None),
        depth_rule=dict(tol="1e-3 + 2 * z^2 / (near * 2^24)", hard_cap_m=DEPTH_HARD_CAP_M, near=DEPTH_NEAR_EXPECTED, min_fraction=DEPTH_MATCH_FRACTION),
        frames_rendered=len(audits), status="complete_snapshot" if max_rows is None else "partial_smoke_snapshot",
        results=[f"{r['identity']}_{r['decision_index']:04d}.json" for r in results], labeler_sha256=labeler_sha,
        seconds=time.time() - started))
    return len(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--out-name", default="semantic_evaluation_v3_2")
    a = parser.parse_args()
    evaluate(a.run.resolve(), max_rows=a.max_rows, out_name=a.out_name)
