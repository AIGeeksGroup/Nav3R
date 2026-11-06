"""Wrong-scene donor bank for the paper ablations (2026-10-12).  READ-ONLY on the HM3D-train capture; writes only OUT.
Donors: per goal category, training-capture episodes ordered by sha256('nav3r-ws-bank-v1|' + identity), the first 24 with
>= 3 decisions (outcome-blind).  For every donor decision the deployed map is replayed exactly (p1v2_common.MapState, M0 =
LRU 131072 @ 3 cm, rollback-aware; recorded map sha256 asserted) and stored RELATIVE to that decision's reference camera
(rel = R^T (p - t), OpenGL c2w), so the closed-loop control can place it in front of the current agent:
world = R_cur rel + t_cur.  Output: OUT/<identity>/<decision:04d>.npz + OUT/ws_catalog.json.
Usage: build_ws_bank_v1.py OUT [--per-cat 24] [--procs 8]"""
import argparse, hashlib, json, os, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np

PUB = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication')
sys.path.insert(0, str(PUB / 'bare_redo_p1_20261007_r1'))
import p1v2_common as C  # noqa: E402  (read-only import)

VAL_SEL = PUB / 'bare_redo_closedloop_e1p1_20261008_r1/selection1000.json'


def _init():
    try:
        os.sched_setaffinity(0, range(os.cpu_count()))
    except Exception:
        pass


def replay(job):
    ident, files, out = job
    st = C.MapState(C.POLICIES['M0']); rows = []
    od = Path(out) / ident; od.mkdir(parents=True, exist_ok=False)
    for dec in sorted(files):
        with np.load(files[dec], allow_pickle=False) as z:
            C.apply_inflow({'M0': st}, z)
            assert st.sha() == str(z['map_sha256']), ('replayed map sha != recorded', ident[:12], dec)
            ref = np.asarray(z['reference_pose_c2w_opengl'], np.float64); R = ref[:3, :3]; t = ref[:3, 3]
            cat = str(z['goal_category']); assert int(z['decision_index']) == dec
        pkg = st.package()
        rel = ((pkg['point_cloud_world'].astype(np.float64) - t) @ R).astype(np.float32)
        f = od / f'{dec:04d}.npz'
        np.savez_compressed(f, points_rel=rel, colors=pkg['point_colors_uint8'], conf=pkg['point_confidence'], obs=pkg['point_observation_count'], age=pkg['point_age'])
        rows.append(dict(decision=dec, file=str(f), n_points=int(len(rel)), map_sha256=st.sha()))
    return ident, rows, int(st.n_rollbacks)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--per-cat', type=int, default=24); ap.add_argument('--procs', type=int, default=8)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=False); t0 = time.time()
    files, recs = C.inflow_index()
    val_scenes = {e['scene_id'] for e in json.loads(VAL_SEL.read_text())['episodes']}
    bycat = {}
    for ident, r in recs.items():
        if r['object_category'] not in C.GOAL_CATS or ident not in files: continue
        assert C.scene_of(r) not in val_scenes, ('train donor in a val scene', ident[:12])
        dd = files[ident]['inflow']
        if len(dd) < 3 or sorted(dd) != list(range(len(dd))): continue
        bycat.setdefault(r['object_category'], []).append(ident)
    chosen = {c: sorted(v, key=lambda i: hashlib.sha256(('nav3r-ws-bank-v1|' + i).encode()).hexdigest())[:a.per_cat] for c, v in bycat.items()}
    jobs = [(i, files[i]['inflow'], str(out)) for c in sorted(chosen) for i in chosen[c]]
    with Pool(a.procs, initializer=_init) as pool:
        res = pool.map(replay, jobs, chunksize=1)
    rows = {i: (r, nb) for i, r, nb in res}
    cat = dict(schema='nav3r-ws-bank/v1', rule="per category: sha256('nav3r-ws-bank-v1|'+identity) order, first %d train episodes with >= 3 decisions; M0 replay; points relative to the decision reference camera (OpenGL c2w)" % a.per_cat,
               source=str(C.CAP), memory_policy='M0', created=time.time(), seconds=time.time() - t0, categories={})
    for c in sorted(chosen):
        cat['categories'][c] = [dict(identity=i, scene=C.scene_of(recs[i]), n_decisions=len(rows[i][0]), rollbacks=rows[i][1],
                                     decisions=[dict(decision=x['decision'], file=x['file'], n_points=x['n_points'], map_sha256=x['map_sha256'],
                                                     file_sha256=hashlib.sha256(Path(x['file']).read_bytes()).hexdigest()) for x in rows[i][0]]) for i in chosen[c]]
    (out / 'ws_catalog.json').write_text(json.dumps(cat, indent=1))
    print(json.dumps({c: len(v) for c, v in cat['categories'].items()}), 'maps', sum(len(e['decisions']) for v in cat['categories'].values() for e in v), 'seconds', round(time.time() - t0))


if __name__ == '__main__':
    main()
