"""Active-understanding re-scorer v1 (2026-10-12, active redesign).  READ-ONLY on run dirs; writes only under --out.
Replays every scored state exactly as score_active.py (EXT360 copy): same observed frames, same GT semantic render + depth
alignment gate, same cumulative 5 cm reference cloud, same selected states (last natural decision + first decision of each
50-action slot).  Per state it writes
  * orig: the original score_active.measures (verbatim) -> cross-check against the existing state_scores of that run;
  * ref : the FIXED-STATE metric of bare_understanding_actual_clusters (score_points.evaluate, verbatim import): a reference
          point is selected when within r of any predicted point; category = all visible official target instances,
          instance = best-overlap visible target; overlap / precision / recall; reference thinned with score_points.uniform;
          visible targets = official targets with >= 1 reference point (ADDENDUM_2 rule of the fixed-state EXT360).
Usage: score_active_ref_v1.py --run RUN --gpu G --out OUTDIR  |  --tests"""
import argparse, hashlib, importlib.util, json, os, sys, time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

PUB = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication')
UND = PUB / 'bare_redo_und_route_20261007_r1'
LABEL_SHA = None  # filled from the EXT360 freeze at run time (same pin as score_active.py)
sys.dont_write_bytecode = True


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(name, path):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


M = load('_score_points', PUB / 'bare_understanding_point_overlap_20261011_r1/score_points.py')


# ---- verbatim from score_active.py (EXT360 copy) ----
def voxel(x, labels=None):
    if not len(x): return x if labels is None else (x, labels)
    _, idx = np.unique(np.floor(x / .05).astype(np.int64), axis=0, return_index=True); idx = np.sort(idx)
    return x[idx] if labels is None else (x[idx], labels[idx])


def unproject(depth, semantic, pose):
    h, w = depth.shape; v, u = np.mgrid[0:h:4, 0:w:4]; v = v.ravel(); u = u.ravel(); z = depth[v, u]
    f = (w / 2) / np.tan(np.radians(42) / 2); ok = np.isfinite(z) & (z > .03) & (z < 12.)
    xyz = np.stack(((u[ok] + .5 - w / 2) * z[ok] / f, -(v[ok] + .5 - h / 2) * z[ok] / f, -z[ok]), axis=1).astype(np.float32)
    return xyz @ pose[:3, :3].T + pose[:3, 3], semantic[v[ok], u[ok]].astype(np.int32)


def measures(pred, x, labels, targets, observed, radius):
    target = np.isin(labels, list(targets)); n = len(pred)
    if n and len(x):
        d, j = cKDTree(x).query(pred); assigned = np.where(d <= radius, labels[j], -1)
    else: assigned = np.full(n, -1, dtype=np.int32)
    counts = {int(i): int(c) for i, c in zip(*np.unique(assigned, return_counts=True))}
    dominant = max((counts.get(t, 0) for t in targets), default=0)
    success = bool(observed and n >= 50 and dominant > n * .5)
    p = voxel(pred); g = x[target]
    if len(p) and len(g):
        precision = float(np.mean(cKDTree(g).query(p)[0] <= radius))
        recall = float(np.mean(cKDTree(p).query(g)[0] <= radius))
    else: precision = recall = 0.
    return dict(success=success, single_instance_purity=dominant / max(n, 1),
                category_purity=sum(counts.get(t, 0) for t in targets) / max(n, 1),
                unmatched_fraction=counts.get(-1, 0) / max(n, 1), prediction_n=n,
                precision=precision, recall=recall, f1=2 * precision * recall / max(precision + recall, 1e-12), counts=counts)
# ---- end verbatim ----


def ref_metrics(points, xr, idr, vis):
    ds = cKDTree(points).query(xr, k=1)[0] if len(points) and len(xr) else np.full(len(xr), np.inf)
    return {str(r): M.evaluate(ds <= r, idr, vis) for r in (.05, .10, .15)}


def records(run):
    out = {}
    for f in (run / 'rollout').glob('records_*.jsonl'):
        for line in f.open():
            if not line.endswith('\n'): continue
            r = json.loads(line)
            if r.get('status') == 'complete':
                assert r['identity_sha256'] not in out; out[r['identity_sha256']] = r
    return out


def evaluate_run(run, gpu, out):
    assert gpu in (4, 6, 7) and os.environ['CUDA_VISIBLE_DEVICES'] == str(gpu)
    out.mkdir(parents=True, exist_ok=False)
    L = load('_active_labeler', UND / 'label_v3_2.py'); V, _, _ = L.v2_modules(); cfg = L.semantic_config(); scenes = Path(L.cfg()['und']['semantic_scene_root'])
    recs = records(run); rows = [json.loads(l) for l in (run / 'understanding/active_decisions.jsonl').read_text().split('\n')[:-1]]
    assert len({(r['identity'], r['decision']) for r in rows}) == len(rows)
    results = []; nframes = 0; t0 = time.time()
    for ident, rec in recs.items():
        rr = sorted((r for r in rows if r['identity'] == ident), key=lambda r: r['decision'])
        assert [r['decision'] for r in rr] == list(range(len(rec['decision_trace'])))
        selected = {rr[-1]['decision']}; seen_slots = set()
        for r in rr:
            step = int(rec['decision_trace'][r['decision']]['step']); slot = step // 50
            if slot not in seen_slots: selected.add(r['decision']); seen_slots.add(slot)
        manifest = [json.loads(l) for l in Path(rr[0]['observed_frame_manifest']).read_text().splitlines()]
        assert [m['seq'] for m in manifest] == list(range(len(manifest)))
        targets, names = V.target_ids(rec['scene_id'], rec['object_category'])
        assets = list(scenes.glob(f"*-{rec['scene_id']}/{rec['scene_id']}.basis.glb")); assert len(assets) == 1
        sim, planes = L.make_v3(assets[0], cfg, rec)
        objects = {o.semantic_id: o for o in sim.semantic_scene.objects if o is not None}
        assert all(t in objects and objects[t].id == names[t] for t in targets)
        cloud = np.empty((0, 3), np.float32); labels = np.empty(0, np.int32); seen = set(); rendered = 0
        try:
            for r in rr:
                if r['decision'] not in selected: continue
                for m in manifest[rendered:r['observed_frame_count']]:
                    path = Path(r['observed_frame_manifest']).parent.parent / 'observed_frames' / ident / m['file']
                    assert sha(path) == m['file_sha256']
                    with np.load(path) as z:
                        pose = z['sensor_pose_c2w']; depth = z['depth']; pos = z['agent_position']
                    assert hashlib.sha256(pose.tobytes() + depth.tobytes()).hexdigest() == m['key']
                    gt = V.render_pose(sim, pose, pos); delta = np.abs(gt['depth'] - depth)
                    frac = float(np.mean((delta <= L.depth_tolerance(depth, .01)) & (delta <= .02)))
                    assert frac >= .999, ('semantic replay depth mismatch', ident, m['seq'], frac)
                    for t in targets:
                        if np.count_nonzero(gt['semantic'] == t) >= 231: seen.add(t)
                    xx, ll = unproject(gt['depth'], gt['semantic'], pose)
                    cloud, labels = voxel(np.concatenate([cloud, xx]), np.concatenate([labels, ll])); nframes += 1
                rendered = r['observed_frame_count']
                assert sha(r['points_path']) == r['points_sha256']
                with np.load(r['points_path']) as z: a = z['native_world']; b = z['selected_world']
                orig = {str(d): {arm: measures(p, cloud, labels, targets, bool(seen), d) for arm, p in [('native', a), ('deployed', b)]} for d in (.05, .1, .15)}
                xr, idr = M.uniform(cloud.astype(np.float32), labels.astype(np.int64))
                vis = [int(t) for t in sorted(targets) if (idr == t).any()]
                ref = {arm: ref_metrics(p, xr, idr, vis) for arm, p in [('native', a), ('deployed', b)]}
                if not r['point_selected']:
                    assert orig['0.1']['native'] == orig['0.1']['deployed'] and ref['native'] == ref['deployed']
                results.append(dict(identity=ident, scene=rec['scene_id'], category=rec['object_category'], decision=r['decision'],
                                    step=int(rec['decision_trace'][r['decision']]['step']), last_natural_decision=r['decision'] == rr[-1]['decision'],
                                    observed=bool(seen), visible_ref=bool(vis), visible_targets=vis, point_selected=r['point_selected'],
                                    orig=orig, ref=ref, reference_n=int(len(xr)), source_points_sha256=r['points_sha256'],
                                    success_010m=rec.get('success_010m'), stop_called=rec['stop_called']))
        finally:
            sim.close()
    with (out / 'state_scores_ref.jsonl').open('x') as f:
        for r in results: f.write(json.dumps(r, allow_nan=False) + '\n')
    (out / 'complete.json').write_text(json.dumps(dict(run=str(run), episodes=len(recs), states=len(results), frames=nframes, seconds=time.time() - t0,
                                                      scorer_sha256=sha(__file__), score_points_sha256=sha(PUB / 'bare_understanding_point_overlap_20261011_r1/score_points.py'),
                                                      label_v3_2_sha256=sha(UND / 'label_v3_2.py'))))


def tests():
    x = np.array([[0., 0., 0.], [2., 0., 0.]], np.float32); ids = np.array([7, 0])
    r = ref_metrics(np.zeros((5, 3), np.float32), x, ids, [7]); assert r['0.1']['category']['overlap'] == 1.0
    r = ref_metrics(np.array([[0, 0, 0], [2, 0, 0]], np.float32), x, ids, [7]); assert r['0.1']['category']['overlap'] == .5 and r['0.1']['category']['precision'] == .5
    r = ref_metrics(np.empty((0, 3), np.float32), x, ids, [7]); assert r['0.1']['category']['overlap'] == 0
    return dict(passed=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--run'); ap.add_argument('--gpu', type=int); ap.add_argument('--out'); ap.add_argument('--tests', action='store_true')
    a = ap.parse_args()
    if a.tests: print(json.dumps(tests())); sys.exit(0)
    out = Path(a.out).resolve(); assert str(out).startswith(str(PUB / 'bare_active_und_abl_conf360_20261019_r1')), out  # UND-ABL copy: the only line that differs from active_redesign_20261012/score_active_ref_v1.py (sha b41a6771)
    evaluate_run(Path(a.run).resolve(), a.gpu, out)
