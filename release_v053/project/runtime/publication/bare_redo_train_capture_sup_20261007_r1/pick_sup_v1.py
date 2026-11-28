"""Supplementary train capture (user decision 2026-10-07 "要补采"): pick ONE additional official HM3D ObjectNav-v2 TRAIN
episode per train600 scene (145 scenes -> 145 episodes), so the S2 scene partition applies unchanged.
Rule (fixed before any outcome; no outcome or label is read):
  * pool = every episode of the scene's official content file (the same content_path train600 uses) whose identity is
    not in train600 (identity = runner episode_identity(split=train, ...));
  * order = random.Random('20261007:' + scene_id).shuffle(pool indices);
  * take the first candidate that passes exactly the runner/preflight validity checks on the RE-BAKED navmesh
    (r0.17 / h1.41 / climb0.10 / cell0.05): start horizontal snap <= 1e-4 m, start navigable, finite geodesic to ALL
    official goal view points; category must be one of the 6 runner prompts.
  * navmesh fingerprint of every scene must equal expected_fp_train600.json.
Writes selection_sup145.json (runner-compatible entries + audit fields computed on the re-baked navmesh) and
pick_sup_v1_report.json.  Usage: CUDA_VISIBLE_DEVICES=<g> python pick_sup_v1.py <main_pkg> <scene_root> <out_dir>"""
import collections, gzip, hashlib, json, math, random, sys, time
from pathlib import Path
import numpy as np

MAIN = Path(sys.argv[1]); ROOT = Path(sys.argv[2]); OUT = Path(sys.argv[3])
sys.path.insert(0, str(MAIN / 'preflight'))
import preflight_train600_v1 as pf  # noqa: E402  (make / fingerprint / geodesic: identical to the train600 preflight)

CATS = {'chair', 'bed', 'plant', 'toilet', 'tv_monitor', 'sofa'}


def canonical_sha(payload):
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def identity(scene_id, idx, ep):
    return canonical_sha({"dataset": "HM3D ObjectNav-v2", "split": "train", "scene_id": scene_id, "episode_index": int(idx),
                          "episode_id": str(ep.get("episode_id", idx)), "object_category": str(ep["object_category"])})


def main():
    sel = json.loads((MAIN / 'selection_train600.json').read_text())['episodes']
    exp = json.loads((MAIN / 'expected_fp_train600.json').read_text())
    ids600 = {e['identity_sha256'] for e in sel}
    by_scene = collections.defaultdict(list)
    for e in sel:
        by_scene[e['scene_id']].append(e)
    # sanity: the identity formula reproduces train600
    for e in sel[:20]:
        c = json.loads(gzip.open(e['content_path'], 'rt').read()); ep = c['episodes'][int(e['episode_index'])]
        assert identity(e['scene_id'], e['episode_index'], ep) == e['identity_sha256'], e['identity_sha256'][:12]
    out, rep, t0 = [], dict(scenes={}, failures=[]), time.time()
    for k, (sid, eps) in enumerate(sorted(by_scene.items())):
        cps = {e['content_path'] for e in eps}; assert len(cps) == 1, sid
        cp = cps.pop(); c = json.loads(gzip.open(cp, 'rt').read())
        d = sorted(x for split in ('train', 'val') for x in (ROOT / split).glob(f'*-{sid}') if x.is_dir()); assert len(d) == 1, (sid, d)
        sim = pf.make(d[0] / f'{sid}.basis.glb'); pfd = sim.pathfinder
        sha, nv = pf.fingerprint(pfd); assert sha == exp[sid]['sha'] and nv == exp[sid]['n_vert'], (sid, sha, exp[sid])
        pool = [i for i, ep in enumerate(c['episodes']) if identity(sid, i, ep) not in ids600]
        order = list(pool); random.Random('20261007:' + sid).shuffle(order)
        tried, pick = 0, None
        for i in order:
            tried += 1; ep = c['episodes'][i]
            if ep['object_category'] not in CATS:
                continue
            goals = c['goals_by_category'][ep['scene_id'].split('/')[-1] + '_' + ep['object_category']]
            vps = [v['agent_state']['position'] for g in goals for v in g.get('view_points', [])]
            st = np.asarray(ep['start_position'], np.float32); sn = np.asarray(pfd.snap_point(st), np.float32)
            hsnap = float(np.linalg.norm((sn - st)[[0, 2]])); nav = bool(pfd.is_navigable(st))
            if not (math.isfinite(hsnap) and hsnap <= 1e-4 and nav and vps):
                continue
            g0 = pf.geodesic(pfd, st, vps)
            if not math.isfinite(g0):
                continue
            vsn = [float(np.linalg.norm(np.asarray(pfd.snap_point(np.asarray(v, np.float32))) - np.asarray(v, np.float32))) for v in vps]
            pick = dict(content_path=cp, episode_id=str(ep.get('episode_id', i)), episode_index=int(i), identity_sha256=identity(sid, i, ep),
                        object_category=ep['object_category'], scene_id=sid,
                        start_navmesh_snap_distance_m_audit=float(np.linalg.norm(sn - st)), start_navmesh_horizontal_snap_distance_m_audit=hsnap,
                        runtime_initial_dtg_m_audit=g0, dataset_geodesic_distance=float(ep['info']['geodesic_distance']),
                        official_goal_viewpoint_count_audit=len(vps), goal_navmesh_snap_distance_max_m_audit=max(vsn), goal_navmesh_snap_distance_min_m_audit=min(vsn),
                        audit_navmesh='re-baked r0.17/h1.41/climb0.10/cell0.05 (navfix)', subset='sup145')
            break
        sim.close()
        rep['scenes'][sid] = dict(pool=len(pool), tried=tried, picked=(pick or {}).get('identity_sha256'))
        if pick is None:
            rep['failures'].append(sid)
        else:
            out.append(pick)
        print(f'{k + 1}/{len(by_scene)} {sid} pool={len(pool)} tried={tried} ok={pick is not None} t={time.time() - t0:.0f}s', flush=True)
    assert len({e['identity_sha256'] for e in out} & ids600) == 0 and len({e['identity_sha256'] for e in out}) == len(out)
    body = dict(schema='nav3r-hm3d-objectnav-selection/redo-sup-capture', dataset='official HM3D ObjectNav-v2', split='train',
                rule=__doc__.split('Writes')[0].strip(), seed_rule="random.Random('20261007:' + scene_id)", episode_count=len(out),
                unique_scene_count=len({e['scene_id'] for e in out}), category_counts=dict(collections.Counter(e['object_category'] for e in out)),
                excluded_identities_source=str(MAIN / 'selection_train600.json'), episodes=out)
    body['selection_sha256'] = canonical_sha(out)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'selection_sup145.json').write_text(json.dumps(body, indent=1))
    rep.update(n=len(out), category_counts=body['category_counts'], seconds=round(time.time() - t0),
               geo_abs_diff_max=max(abs(e['runtime_initial_dtg_m_audit'] - e['dataset_geodesic_distance']) for e in out))
    (OUT / 'pick_sup_v1_report.json').write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != 'scenes'}))


if __name__ == '__main__':
    main()
