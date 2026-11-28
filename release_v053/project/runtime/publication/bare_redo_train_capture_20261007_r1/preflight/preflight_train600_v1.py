"""REDO preflight (read-only on data): validate the 600 train600 episodes under the RE-BAKED navmesh (r0.17/h1.41/climb0.10/
cell0.05 = dataset generator = MTU3D wrapper), exactly the checks the runner enforces (start horizontal snap <= 1e-4 m and
navigable; initial geodesic to ALL official view points finite) plus agreement of the initial geodesic with the dataset's
info.geodesic_distance, and record the per-scene navmesh fingerprint (same hashing as the runner patch) for the capture audit.
Usage: CUDA_VISIBLE_DEVICES=<g> python preflight_train600_v1.py <selection_used.json> <scene_root> <out.json>"""
import collections, gzip, hashlib, json, math, sys, time
from pathlib import Path
import numpy as np
import habitat_sim
from habitat_sim.agent import AgentConfiguration

SET = {"agent_height": 1.41, "agent_radius": 0.17, "agent_max_climb": 0.1, "cell_height": 0.05}


def fingerprint(pf):
    v = np.round(np.array(pf.build_navmesh_vertices(), np.float64), 4)
    v = v[np.lexsort((v[:, 2], v[:, 1], v[:, 0]))]
    return hashlib.sha256(v.tobytes()).hexdigest()[:16], int(len(v))


def make(scene):
    sc = habitat_sim.SimulatorConfiguration(); sc.scene_id = str(scene); sc.gpu_device_id = 0; sc.enable_physics = False
    s = habitat_sim.CameraSensorSpec(); s.uuid = "rgb"; s.sensor_type = habitat_sim.SensorType.COLOR; s.resolution = [4, 4]; s.position = [0.0, 1.31, 0.0]
    ag = AgentConfiguration(); ag.height = 1.41; ag.radius = 0.17; ag.sensor_specifications = [s]
    sim = habitat_sim.Simulator(habitat_sim.Configuration(sc, [ag]))
    nm = Path(str(scene)).with_suffix("").with_suffix(".navmesh")
    if not sim.pathfinder.is_loaded:
        sim.pathfinder.load_nav_mesh(str(nm))
    ns = habitat_sim.NavMeshSettings(); ns.set_defaults()
    for k, v in SET.items(): setattr(ns, k, v)
    assert sim.recompute_navmesh(sim.pathfinder, ns)
    return sim


def geodesic(pf, start, goals):
    p = habitat_sim.MultiGoalShortestPath(); p.requested_start = np.asarray(start, np.float32); p.requested_ends = np.asarray(goals, np.float32)
    return float(p.geodesic_distance) if pf.find_path(p) else float("inf")


def main():
    sel = json.load(open(sys.argv[1]))["episodes"]; root = Path(sys.argv[2]); out = sys.argv[3]
    by_scene = collections.defaultdict(list)
    for e in sel: by_scene[e["scene_id"]].append(e)
    res = dict(settings=SET, n=len(sel), scenes={}, episodes={}, failures=[]); t0 = time.time(); cache = {}
    for k, (sid, eps) in enumerate(sorted(by_scene.items())):
        d = sorted(x for split in ("train", "val") for x in (root / split).glob(f"*-{sid}") if x.is_dir())
        assert len(d) == 1, (sid, d)
        sim = make(d[0] / f"{sid}.basis.glb"); pf = sim.pathfinder
        sha, nv = fingerprint(pf); res["scenes"][sid] = dict(area=round(float(pf.navigable_area), 3), n_vert=nv, sha=sha)
        for e in eps:
            cp = e["content_path"]
            if cp not in cache: cache.clear(); cache[cp] = json.loads(gzip.open(cp, "rt").read())
            c = cache[cp]; ep = c["episodes"][int(e["episode_index"])]
            goals = c["goals_by_category"][ep["scene_id"].split("/")[-1] + "_" + ep["object_category"]]
            vps = [v["agent_state"]["position"] for g in goals for v in g.get("view_points", [])]
            st = np.asarray(ep["start_position"], np.float32); sn = np.asarray(pf.snap_point(st), np.float32)
            hsnap = float(np.linalg.norm((sn - st)[[0, 2]])); nav = bool(pf.is_navigable(st))
            g0 = geodesic(pf, st, vps); ds = float(ep["info"]["geodesic_distance"])
            ok = bool(math.isfinite(hsnap) and hsnap <= 1e-4 and nav and math.isfinite(g0))
            row = dict(scene=sid, start_hsnap=hsnap, navigable=nav, init_geodesic=g0 if math.isfinite(g0) else None, dataset_geodesic=ds,
                       geo_abs_diff=(abs(g0 - ds) if math.isfinite(g0) else None), runner_ok=ok)
            res["episodes"][e["identity_sha256"]] = row
            if not ok: res["failures"].append(dict(id=e["identity_sha256"], **row))
        sim.close()
        print(f"{k + 1}/{len(by_scene)} {sid} eps={len(eps)} fails={len(res['failures'])} t={time.time() - t0:.0f}s", flush=True)
    diffs = [r["geo_abs_diff"] for r in res["episodes"].values() if r["geo_abs_diff"] is not None]
    res["summary"] = dict(runner_ok=sum(r["runner_ok"] for r in res["episodes"].values()), failures=len(res["failures"]),
                          geo_within_2cm=sum(d <= 0.02 for d in diffs), geo_diff_max=max(diffs) if diffs else None, seconds=round(time.time() - t0))
    json.dump(res, open(out, "w"), indent=1); print(json.dumps(res["summary"]))


if __name__ == "__main__":
    main()
