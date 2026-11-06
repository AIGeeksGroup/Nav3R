"""E7 semantic-instance GT step for one bare-route run directory (habitat39 env, one GPU).

Independent evaluation-side replay, run AFTER the routes; never imported by the policy.  The
labeler is the long-history v2 one, reused by SHA-pinned import (v2/source/evaluate_long_history.py):

  * every model input frame of the episode is re-rendered at its recorded sensor pose in the
    annotated semantic scene (depth must agree within 1 mm on >= 99.9 % of pixels);
  * candidate support points (the policy's own merged object masks over its own point cloud) are
    joined to the input RGB-D rays (exact legacy MTU3D projection, 1 mm ray/depth consistency) and
    take the semantic-instance id of that pixel;
  * a candidate is POSITIVE when it has >= 50 matched support points and one official
    target-category instance holds > 50 % of them (``score_candidates``);
  * the target counts as OBSERVED when any earlier input frame shows >= 231 pixels of a target instance.

The v2 ``score_candidates`` scores three historical arm names; E7 has one executed arm ("bare") and
computes every point readout later by replay, so the pair is passed through a shim that aliases
the three names to the bare logits and only the labeler's candidate/positive output is kept (the
bare arm score is recomputed here with the same argmax rule and cross-checked).
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True  # the v2 labeler directory is pre-existing and read-only
P = Path(__file__).resolve().parent
sys.path.insert(0, str(P))
import e7_support  # noqa: E402

e7_support.import_v2()
import evaluate_long_history as v2  # noqa: E402  (pinned v2 labeler)
from long_history_support import select_rows  # noqa: E402
from prepare_and_probe_semantics import S as SCENE_ROOT  # noqa: E402

RESULT_SCHEMA = "nav3r-e7-bare-route-semantic-gt/v1"
V2_ARMS = ("baseline", "correct_deployed", "correct_raw_v182")


def sha(path):
    return e7_support.sha(path)


def json_write(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False))
    os.replace(temp, path)


def scene_config():
    config = SCENE_ROOT / "hm3d_annotated_val_basis.scene_dataset_config.json"
    if not config.is_file():
        raise FileNotFoundError(f"v2 semantic scene dataset config missing: {config}")
    return config


def bare_arm(pair, positives, observed):
    valid = np.array(pair["candidate_valid"], bool)
    real = np.array(pair["candidate_is_object"], bool)
    scores = np.array([x if x is not None else -np.inf for x in pair["bare"]["ground_logits"]])
    active = valid & real
    pred = int(np.argmax(np.where(active, scores, -np.inf))) if active.any() else -1
    hit = pred in positives
    return dict(predicted_candidate=pred, grounding_correct=bool(hit),
                observed_target_grounding_correct=bool(observed and hit))


def evaluate(run, *, max_rows=None):
    config = scene_config()
    rows_path = run / "rollout/paired_evaluation.jsonl"
    if not rows_path.exists():
        raise FileNotFoundError(rows_path)
    all_rows = [json.loads(s) for s in rows_path.read_text().splitlines() if s.strip()]
    for row in all_rows:
        pair = row["pair"]
        assert pair["schema"] == e7_support.PAIR_SCHEMA and pair["same_state"] and not pair["teacher_used_by_model"]
        assert pair["rollout_policy"] == e7_support.BARE_POLICY and pair["executed_arm"] == "bare"
        assert not pair["task_adapter_used"] and not pair["point_adapter_used"] and not pair["v183_used"]
    rows = select_rows(all_rows)
    if max_rows is not None:
        rows = rows[:max_rows]
    assert len({(r["pair"]["episode_identity_sha256"], r["pair"]["decision_index"]) for r in rows}) == len(rows)
    out = run / "semantic_evaluation"
    out.mkdir(exist_ok=True)
    identity = None
    sim = None
    frames = []
    frame_keys = set()
    targets = None
    results = []
    audits = []
    started = time.time()
    for row in rows:
        pair = row["pair"]
        new_id = pair["episode_identity_sha256"]
        dest = out / f"{new_id}_{pair['decision_index']:04d}.json"
        if new_id != identity:
            if sim is not None:
                sim.close()
            identity = new_id
            frames = []
            frame_keys = set()
            scene = row["scene_id"]
            targets, names = v2.target_ids(scene, row["object_category"])
            assets = list(SCENE_ROOT.glob(f"*-{scene}/{scene}.basis.glb"))
            assert len(assets) == 1, (scene, assets)
            sim = v2.make(assets[0], config, True)
            objmap = {o.semantic_id: o for o in sim.semantic_scene.objects if o is not None}
            assert all(t in objmap and objmap[t].id == names[t] for t in targets), "official object-ID mismatch"
        support = row["support"]
        assert sha(support["support_path"]) == support["support_sha256"]
        assert sha(support["observation_path"]) == support["observation_sha256"]
        assert sha(pair["cache_path"]) == pair["cache_sha256"]
        key = None
        for rgb, depth, pose, pos in v2.input_frames(support, frame_keys):
            key = hashlib.sha256(pose.tobytes() + depth.tobytes()).hexdigest()
            if key in frame_keys:
                continue
            gt = v2.render_pose(sim, pose, pos)
            delta = np.abs(gt["depth"] - depth)
            audit = dict(frame_sha256=key, depth_fraction_within_1mm=float((delta <= .001).mean()),
                         depth_max_abs_delta=float(delta.max()),
                         rgb_mean_abs_delta=float(np.abs(gt["rgb"][..., :3].astype(float) - rgb.astype(float)).mean()),
                         semantic_ids_count=len(np.unique(gt["semantic"])))
            if audit["depth_fraction_within_1mm"] < .999:
                json_write(out / "alignment_failure.json", audit)
                raise ValueError("semantic replay depth mismatch")
            audits.append(audit)
            visible = max(int(np.count_nonzero(gt["semantic"] == t)) for t in targets)
            frames.append(dict(pose=pose.copy(), depth=depth.copy(), gt_depth=gt["depth"].copy(),
                               semantic=gt["semantic"].copy(), visible=visible, key=key))
            frame_keys.add(key)
        with np.load(support["support_path"]) as data:
            points = data["points_mtu_xzy"]
            shape = data["mask_shape"]
            mask = np.unpackbits(data["mask_packed"], axis=0)[:int(shape[0])].astype(bool)
            assert mask.shape == tuple(shape)
        labels, errors = v2.point_labels(points, frames)
        observed = any(f["visible"] >= 231 for f in frames)
        current_key = support.get("current_observation_key", key)
        current_frame = next(f for f in frames if f["key"] == current_key)
        # v2 labeler verbatim; the three historical arm names are aliased to the bare logits and
        # only the labeler's candidate/positive output is used.
        shim = dict(pair, **{arm: pair["bare"] for arm in V2_ARMS})
        positives, candidates, v2_arms = v2.score_candidates(shim, mask, labels, targets, observed)
        arms = dict(bare=bare_arm(pair, positives, observed))
        assert all(v2_arms[arm]["predicted_candidate"] == arms["bare"]["predicted_candidate"] for arm in V2_ARMS)
        assert all(v2_arms[arm]["observed_target_grounding_correct"] == arms["bare"]["observed_target_grounding_correct"] for arm in V2_ARMS)
        result = dict(schema=RESULT_SCHEMA, identity=identity, scene=scene, long_history=row["long_history"],
                      category=row["object_category"], controller=pair["rollout_controller"], executed_arm=pair["executed_arm"],
                      decision_index=pair["decision_index"], official_target_instance_ids=sorted(targets),
                      gt_loaded_after_predictions=True, observed_target=observed,
                      current_target_visible=current_frame["visible"] >= 231,
                      unique_model_input_views=len(frames), max_target_visible_pixels=max(f["visible"] for f in frames),
                      proposal_recall=bool(positives), positive_candidates=positives, candidates=candidates,
                      support_match_fraction=float((labels >= 0).mean()) if len(labels) else None,
                      support_match_error_max=float(errors[np.isfinite(errors)].max()) if np.isfinite(errors).any() else None,
                      arms=arms, source_pair_sha256=pair["cache_sha256"], cache_kind=pair["cache_kind"],
                      point_cache_available=pair["point_cache_available"], support_sha256=support["support_sha256"],
                      labeler="v2/source/evaluate_long_history.py (pinned)", labeler_sha256=e7_support.CFG["v2_module_sha256"]["source/evaluate_long_history.py"])
        json_write(dest, result)
        results.append(result)
        print(json.dumps(dict(identity=identity[:10], decision=pair["decision_index"], slot=row["long_history"]["slot"],
                              observed=observed, positives=positives, matched=result["support_match_fraction"],
                              objects=len(candidates), seconds=round(time.time() - started, 1))), flush=True)
    if sim is not None:
        sim.close()
    json_write(out / "sensor_audits.json", audits)
    json_write(out / "evaluation_complete.json", dict(
        schema="nav3r-e7-bare-route-semantic-gt-complete/v1", rows=len(results),
        identities=len({r["identity"] for r in results}), source_rows_sha256=sha(rows_path),
        natural_decisions=len(all_rows), selected_slot_states=len(select_rows(all_rows)), max_rows=max_rows,
        status="complete_snapshot" if max_rows is None else "partial_smoke_snapshot",
        results=[f"{r['identity']}_{r['decision_index']:04d}.json" for r in results], seconds=time.time() - started))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path, help="run directory holding rollout/paired_evaluation.jsonl")
    parser.add_argument("--max-rows", type=int, default=None, help="smoke only: label at most this many selected states")
    args = parser.parse_args()
    evaluate(args.run.resolve(), max_rows=args.max_rows)
