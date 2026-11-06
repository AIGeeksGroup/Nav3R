#!/usr/bin/env python3
"""Exp 0, offline half: how much room is there for better object grounding, with ZERO new rollouts.

Every E1 bare record already stores, per decision, `candidate_locs_habitat_world_xyz`,
`candidate_real_object_mask`, `ground_logits`, `decision_logits`, `is_object_decision` and
`selected_object_index`.  Joined with the official goal instances of the episode, that is enough to
answer -- exactly, on the 983 episodes E1 measured -- the questions that decide whether the closed-
loop oracle panel is worth any GPU time at all:

  reachable      of the object-class decisions, how often was ANY object candidate within the
                 oracle radius of a true goal instance?  (If this is low, grounding is not the
                 bottleneck: the target simply is not in the candidate set yet.)
  bare_correct   how often was the candidate the bare policy actually chose within that radius?
  fixable        reachable AND NOT bare_correct: the decisions the oracle arm would change.
  unchanged      reachable AND bare_correct AND the oracle would pick the same candidate.

*** THIS IS A CHEATING DIAGNOSTIC, NOT A RESULT. ***  It reads official goal coordinates.  It is
also an OPEN-LOOP bound: it says which single decisions the oracle would alter, not what the
resulting trajectory would do, because changing decision t changes every later state.  Only the
closed-loop oracle_object arm can give the end-to-end ceiling, and that is itself a cheating bound.

It never modifies anything and never needs a GPU.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import time
from pathlib import Path

import numpy as np

RUNTIME = Path("/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/"
               "physbench_nav3r_objectnav_20260814/runtime")
E1 = RUNTIME / "publication/bare_e1_full983_20260918_r1"
SCHEMA = "nav3r-pcv-oracle-ceiling-offline/v1"


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as s:
        for b in iter(lambda: s.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def goal_centers(selection_path: Path) -> dict[str, np.ndarray]:
    """identity -> official goal-instance CENTERS (HM3D world [x, y, z]) of the target category."""
    eps = json.loads(Path(selection_path).read_text())["episodes"]
    if isinstance(eps, dict):
        eps = [dict(v, identity_sha256=k) for k, v in eps.items()]
    cache, out = {}, {}
    for e in eps:
        cpath = e["content_path"]
        if cpath not in cache:
            with gzip.open(cpath, "rt") as f:
                cache[cpath] = json.load(f)
        content = cache[cpath]
        ep = content["episodes"][int(e["episode_index"])]
        assert str(ep["object_category"]) == str(e["object_category"])
        key = f"{Path(ep['scene_id']).name}_{ep['object_category']}"
        out[e["identity_sha256"]] = np.asarray(
            [g["position"] for g in content["goals_by_category"][key]], dtype=np.float64)
    return out


def read_records(root: Path, glob: str):
    for f in sorted(Path(root).glob(glob)):
        for line in f.open():
            if line.endswith("\n") and line.strip():
                x = json.loads(line)
                if x.get("status") == "complete":
                    yield x


def decision_rows(record, goals_for_episode):
    """Per object-class decision: the object subset, its world positions, and its goal distances.

    CANDIDATE SUBSET.  `candidate_real_object_mask` ALONE, because that is literally the mask the
    deployed code takes its argmax over (third_party/MTU3D/hm3d-online/data_utils.py:652 and :671)
    and the index `selected_object_index` indexes into.  The closed-loop arm asserts that this mask
    is a subset of query_pad_masks, so `real` and `valid & real` are the same set; the arm records
    a sha256 of its own world positions so the two can be compared row by row
    (--cross-check-package), rather than assumed equal.

    OBJECT DECISIONS come from the RECORDED `is_object_decision` flag, which data_utils computed
    with the real deployed branch (including its minimum-decision-index rule).  No index filter is
    applied here; an earlier version took a minimum_object_decision_index argument it never used.
    """
    g = goals_for_episode
    for t in record["decision_trace"]:
        d = t["details"]
        if not d.get("is_object_decision"):
            continue
        assert d["output_frame"] == "habitat_world"
        locs = np.asarray(d["candidate_locs_habitat_world_xyz"], dtype=np.float64)
        real = np.asarray(d["candidate_real_object_mask"], dtype=bool)
        ids = np.flatnonzero(real)
        if ids.size == 0:
            continue
        dist = np.linalg.norm(locs[ids][:, None, :] - g[None, :, :], axis=2).min(axis=1)
        sel = d.get("selected_object_index")
        assert sel is not None and 0 <= int(sel) < ids.size
        yield t, d, locs, ids, dist, int(sel)


def world_sha256(locs) -> str:
    """The same digest the online arm records (sha256 over the float64 bytes of the [N,3] world
    positions), so the two can be compared exactly."""
    return hashlib.sha256(np.asarray(locs, dtype=np.float64).tobytes()).hexdigest()


def analyse(records, goals, radius_m, *, only_when_bare_wrong=False):
    rows = []
    for x in records:
        g = goals.get(x["identity_sha256"])
        if g is None or g.size == 0:
            continue
        assert x["official_goal_coordinates_passed_to_policy"] is False, "E1 records must be honest"
        for t, d, locs, ids, dist, sel in decision_rows(x, g):
            oracle = int(np.argmin(dist))
            reachable = bool(dist[oracle] <= radius_m)
            bare_correct = bool(dist[int(sel)] <= radius_m)
            fires = bool(reachable and not (only_when_bare_wrong and bare_correct))
            rows.append(dict(
                identity=x["identity_sha256"], scene=x.get("scene_id"),
                category=t.get("official_goal_category") or d.get("official_goal_category"),
                step=t.get("step"), decision_index=t.get("decision_index"),
                object_candidates=int(ids.size), candidate_count=int(real_count(d)),
                bare_object_index=int(ids[int(sel)]), oracle_object_index=int(ids[oracle]),
                bare_distance_m=float(dist[int(sel)]), oracle_distance_m=float(dist[oracle]),
                reachable=reachable, bare_correct=bare_correct,
                oracle_fires=fires,
                would_change=bool(fires and oracle != int(sel)),
                stop_called=bool(x.get("stop_called")), final_dtg_m=float(x["final_dtg_m"]),
                episode_success=bool(x.get("stop_called") and float(x["final_dtg_m"]) <= 0.25)))
    return rows


def real_count(details) -> int:
    return len(details["candidate_real_object_mask"])


def cross_check_package(package: Path, selection: Path, radius_m: float) -> dict:
    """Prove that this offline ceiling describes the arm that actually ran.

    For every object-class decision of an oracle run it recomputes, from the RECORD alone, the world
    positions, the nearest-goal distance of the oracle pick and of the bare pick, and the picked
    candidate index -- then compares them with what the ARM wrote in its audit row.  If the two
    disagree, the 'reachable / bare-correct / fixable / would-change' rates this script reports do
    not predict the arm's behaviour, which is exactly the basis of the 'is the panel worth GPU
    time?' recommendation.
    """
    package = Path(package)
    cfg = json.loads((package / "package_config.json").read_text())
    goals = goal_centers(selection)
    report = {"package": str(package), "arms": {}}
    for arm, spec in cfg["arms"].items():
        if not spec["runs"] or not spec["oracle"]:
            continue
        compared = mismatched = 0
        detail = []
        for run in sorted((package / "runs" / arm).glob("*")):
            audits = [json.loads(l) for l in (run / "actual_execution_audit.jsonl").open()
                      if l.strip()] if (run / "actual_execution_audit.jsonl").exists() else []
            by_key = {(a["identity_sha256"], int(a["decision_index"])): a for a in audits}
            for f in sorted((run / "rollout").glob("records_*.jsonl")):
                for line in f.open():
                    if not line.strip():
                        continue
                    x = json.loads(line)
                    if x.get("status") != "complete":
                        continue
                    g = goals.get(x["identity_sha256"])
                    if g is None or g.size == 0:
                        continue
                    for index, t in enumerate(x["decision_trace"]):
                        a = by_key.get((x["identity_sha256"], index))
                        if a is None or not a["active_class_object"]:
                            continue
                        d = t["details"]
                        locs = np.asarray(d["candidate_locs_habitat_world_xyz"], dtype=np.float64)
                        real = np.asarray(d["candidate_real_object_mask"], dtype=bool)
                        ids = np.flatnonzero(real)
                        dist = np.linalg.norm(locs[ids][:, None, :] - g[None, :, :], axis=2).min(axis=1)
                        oracle = int(np.argmin(dist))
                        rec = dict(
                            world_sha256=world_sha256(locs),
                            object_candidate_count=int(ids.size),
                            oracle_nearest_distance_m=float(dist[oracle]),
                            oracle_index=int(ids[oracle]))
                        arm_row = dict(
                            world_sha256=a.get("candidate_world_xyz_sha256"),
                            object_candidate_count=int(a["object_candidate_count"]),
                            oracle_nearest_distance_m=a["oracle_nearest_distance_m"],
                            oracle_index=(a["oracle_pick"] if a["oracle_pick"] is not None
                                          else int(ids[oracle])))
                        ok = (rec["world_sha256"] == arm_row["world_sha256"]
                              and rec["object_candidate_count"] == arm_row["object_candidate_count"]
                              and abs(rec["oracle_nearest_distance_m"]
                                      - float(arm_row["oracle_nearest_distance_m"])) <= 1e-4
                              and rec["oracle_index"] == arm_row["oracle_index"])
                        compared += 1
                        mismatched += (not ok)
                        if not ok or len(detail) < 8:
                            detail.append(dict(identity=x["identity_sha256"][:12],
                                               decision=index, agree=bool(ok),
                                               record=rec, arm=arm_row))
        report["arms"][arm] = dict(object_decisions_compared=compared, mismatched=mismatched,
                                   agree=bool(compared and not mismatched), examples=detail)
    return report


def summarise(rows, radius_m):
    if not rows:
        return {}
    by_scene = collections.defaultdict(list)
    for r in rows:
        by_scene[r["scene"]].append(r)

    def rate(key, sub=None):
        sel = [r for r in rows if sub is None or r[sub]]
        return (float(np.mean([r[key] for r in sel])) if sel else None, len(sel))

    def scene_macro(key, sub=None):
        vals = []
        for s, rs in by_scene.items():
            sel = [r for r in rs if sub is None or r[sub]]
            if sel:
                vals.append(float(np.mean([r[key] for r in sel])))
        return float(np.mean(vals)) if vals else None

    reachable, n = rate("reachable")
    bare_correct, _ = rate("bare_correct")
    fixable = float(np.mean([r["reachable"] and not r["bare_correct"] for r in rows]))
    return dict(
        object_class_decisions=n, episodes=len({r["identity"] for r in rows}),
        scenes=len(by_scene), oracle_radius_m=radius_m,
        object_decision_source="the RECORDED details.is_object_decision flag, i.e. the deployed "
                               "branch data_utils.py:665-672 actually took; no decision-index "
                               "filter is applied here",
        candidate_subset="details.candidate_real_object_mask alone, the mask data_utils.py:652 "
                         "takes its argmax over and selected_object_index indexes into",
        reachable_rate=reachable, reachable_rate_scene_macro=scene_macro("reachable"),
        bare_correct_rate=bare_correct, bare_correct_rate_scene_macro=scene_macro("bare_correct"),
        bare_correct_given_reachable=rate("bare_correct", "reachable")[0],
        fixable_rate=fixable,
        oracle_fires_rate=rate("oracle_fires")[0],
        would_change_rate=rate("would_change")[0],
        median_bare_distance_m=float(np.median([r["bare_distance_m"] for r in rows])),
        median_oracle_distance_m=float(np.median([r["oracle_distance_m"] for r in rows])),
        episodes_with_any_fixable=len({r["identity"] for r in rows
                                       if r["reachable"] and not r["bare_correct"]}),
        episodes_with_any_reachable=len({r["identity"] for r in rows if r["reachable"]}),
        successful_episodes=len({r["identity"] for r in rows if r["episode_success"]}),
    )


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--records-root", type=Path, default=E1)
    p.add_argument("--records-glob", default="runs/*/rollout/records_*.jsonl")
    p.add_argument("--selection", type=Path, default=E1 / "selection983.json")
    p.add_argument("--oracle-radius-m", type=float, action="append")
    p.add_argument("--only-when-bare-wrong", action="store_true",
                   help="score the gated rule (fire only when the bare pick is outside the radius) "
                        "instead of the literal one; both are reported side by side anyway")
    p.add_argument("--cross-check-package", type=Path, default=None,
                   help="an oracle nav-arm package: recompute the arm's oracle geometry from its "
                        "OWN rollout records and assert it matches the arm's audit rows")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--selftest", action="store_true")
    a = p.parse_args(argv)
    if a.cross_check_package:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        rep = cross_check_package(a.cross_check_package, a.selection,
                                  float((a.oracle_radius_m or [1.0])[0]))
        (out / "cross_check.json").write_text(json.dumps(rep, indent=2, allow_nan=False))
        print(json.dumps(rep, indent=2))
        return 0
    if a.selftest:
        g = np.array([[0.0, 0.0, 0.0]])
        rec = [dict(identity_sha256="i", scene_id="s", stop_called=True, final_dtg_m=0.1,
                    status="complete", official_goal_coordinates_passed_to_policy=False,
                    decision_trace=[dict(step=1, official_goal_category="bed", details=dict(
                        is_object_decision=True, output_frame="habitat_world",
                        candidate_locs_habitat_world_xyz=[[5., 0., 0.], [0.3, 0., 0.], [9., 0., 0.]],
                        candidate_real_object_mask=[True, True, False],
                        selected_object_index=0))])]
        rows = analyse(rec, {"i": g}, 1.0)
        assert len(rows) == 1 and rows[0]["reachable"] and not rows[0]["bare_correct"]
        assert rows[0]["would_change"] and abs(rows[0]["oracle_distance_m"] - 0.3) < 1e-9
        assert rows[0]["oracle_fires"] and rows[0]["bare_object_index"] == 0
        assert rows[0]["oracle_object_index"] == 1
        # the gated rule must NOT suppress a decision whose bare pick is wrong
        assert analyse(rec, {"i": g}, 1.0, only_when_bare_wrong=True)[0]["oracle_fires"]
        rec[0]["decision_trace"][0]["details"]["selected_object_index"] = 1
        rows = analyse(rec, {"i": g}, 1.0)
        assert rows[0]["bare_correct"] and not rows[0]["would_change"] and rows[0]["oracle_fires"]
        # ... and it MUST suppress this one, where the bare pick is already inside the radius
        assert not analyse(rec, {"i": g}, 1.0, only_when_bare_wrong=True)[0]["oracle_fires"]
        rows = analyse(rec, {"i": g}, 0.1)
        assert not rows[0]["reachable"] and not rows[0]["bare_correct"]
        s = summarise(analyse(rec, {"i": g}, 1.0), 1.0)
        assert s["object_class_decisions"] == 1 and s["bare_correct_rate"] == 1.0
        # the digest the arm records must be reproducible from the record's own array
        locs = rec[0]["decision_trace"][0]["details"]["candidate_locs_habitat_world_xyz"]
        assert world_sha256(locs) == world_sha256(np.asarray(locs, dtype=np.float64))
        assert len(world_sha256(locs)) == 64
        print("selftest OK: oracle ceiling rows, gated rule, radius sensitivity, summary, "
              "world-position digest")
        return 0
    radii = a.oracle_radius_m or [1.0, 1.5, 2.0]
    started = time.time()
    goals = goal_centers(a.selection)
    records = list(read_records(a.records_root, a.records_glob))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    result = dict(schema=SCHEMA, generated=time.time(), cheating_diagnostic=True,
                  confirmatory=False, exploratory=True,
                  reads_official_goal_coordinates=True, open_loop_only=True,
                  caveat="open-loop: it says which single decisions an oracle would alter, not what "
                         "the resulting trajectory would do; only the closed-loop oracle_object arm "
                         "gives the end-to-end (still cheating) ceiling",
                  records_root=str(a.records_root), records=len(records),
                  selection=str(a.selection), selection_sha256=sha256_file(a.selection),
                  by_radius={}, by_radius_only_when_bare_wrong={})
    rows_by_radius = {}
    for r in radii:
        rows = analyse(records, goals, float(r))
        rows_by_radius[str(r)] = rows
        result["by_radius"][str(r)] = summarise(rows, float(r))
        gated = analyse(records, goals, float(r), only_when_bare_wrong=True)
        result["by_radius_only_when_bare_wrong"][str(r)] = summarise(gated, float(r))
    result["runtime_seconds"] = time.time() - started
    (out / "oracle_ceiling_offline.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    (out / "rows.json").write_text(json.dumps(rows_by_radius[str(radii[0])], indent=2, allow_nan=False))
    print(json.dumps({k: v for k, v in result.items() if k != "by_radius"}, indent=2))
    print(json.dumps(result["by_radius"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
