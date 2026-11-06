"""compare a trial capture of one episode with the frozen capture of the same identity: record, trace, inflow and head caches.  Usage: cmp_capture.py TRIAL_RUN_DIR IDENTITY"""
import collections, glob, json, os, sys
from pathlib import Path
import numpy as np
R = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication/bare_redo_train_capture_20261007_r1')
trial = Path(sys.argv[1]); ident = sys.argv[2]
rec = None; fdir = None
for f in sorted(glob.glob(str(R / 'runs/cap_train_chunk*/rollout/records_*.jsonl'))):
    for l in open(f):
        if ident in l[:800]:
            x = json.loads(l)
            if x['identity_sha256'] == ident and x.get('status') == 'complete':
                rec = x; fdir = Path(f).parents[1]
mine = None
for f in glob.glob(str(trial / 'rollout/records_*.jsonl')):
    for l in open(f):
        x = json.loads(l)
        if x['identity_sha256'] == ident: mine = x
out = dict(identity=ident[:12], frozen_chunk=fdir.name, trial_record=mine is not None)
if mine is None:
    print(json.dumps(out)); sys.exit(1)
out['headline'] = {k: (mine.get(k), rec.get(k), mine.get(k) == rec.get(k)) for k in ('status', 'success_010m', 'success_025m', 'spl_010m', 'final_dtg_m', 'stop_called', 'decision_count', 'steps', 'collisions', 'path_length_m')}


def actions(r): return [(s.get('action') if isinstance(s, dict) else s) for s in r['action_trace']]


out['actions_identical'] = actions(mine) == actions(rec); out['n_actions'] = (len(mine['action_trace']), len(rec['action_trace']))
mx = {}; diffs = collections.Counter()


def walk(x, y, p):
    if isinstance(x, dict) and isinstance(y, dict):
        for k in x.keys() | y.keys(): walk(x.get(k), y.get(k), p + '.' + str(k))
    elif isinstance(x, list) and isinstance(y, list):
        if len(x) != len(y): diffs[p + '[len]'] += 1
        for u, v in zip(x, y): walk(u, v, p + '[]')
    elif isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool):
        if x != y: diffs[p] += 1; mx[p] = max(mx.get(p, 0.0), abs(x - y))
    elif x != y:
        diffs[p] += 1


walk(mine['decision_trace'], rec['decision_trace'], 'dt')
out['decision_trace_differing_fields'] = len(diffs); out['decision_trace_top'] = diffs.most_common(10); out['decision_trace_max_abs'] = sorted(mx.items(), key=lambda t: -t[1])[:10]
inf = []
for f in sorted(glob.glob(str(trial / f'clouds/inflow_{ident}_*.npz'))):
    g = fdir / 'clouds' / os.path.basename(f)
    if not g.exists(): inf.append(dict(file=os.path.basename(f)[-9:], frozen_exists=False)); continue
    a, b = np.load(f), np.load(g); row = dict(decision=int(os.path.basename(f)[:-4].rsplit('_', 1)[1]))
    row['map_sha_equal'] = str(a['map_sha256']) == str(b['map_sha256']); row['map_step'] = (int(a['map_step']), int(b['map_step'])); row['map_count'] = (int(a['map_count']), int(b['map_count']))
    row['keys_equal'] = sorted(a.files) == sorted(b.files)
    row['array_bitexact'] = {k: bool(a[k].shape == b[k].shape and np.array_equal(a[k], b[k])) for k in ('points', 'colors', 'confidence', 'update_steps', 'update_counts', 'update_poses') if k in a.files}
    row['highres_point_count'] = (int(a['highres_point_count']), int(b['highres_point_count']))
    inf.append(row)
out['inflow'] = inf; out['n_inflow'] = (len(inf), len(glob.glob(str(fdir / f'clouds/inflow_{ident}_*.npz'))))
hd = []
for f in sorted(glob.glob(str(trial / f'clouds/head_{ident}_*.npz'))):
    g = fdir / 'clouds' / os.path.basename(f)
    if not g.exists(): hd.append(dict(file=os.path.basename(f)[-9:], frozen_exists=False)); continue
    a, b = np.load(f), np.load(g); row = dict(decision=int(os.path.basename(f)[:-4].rsplit('_', 1)[1]), keys_equal=sorted(a.files) == sorted(b.files))
    for k in ('qfeat', 'baseline_ground_logits'):
        if a[k].shape == b[k].shape:
            row[k + '_maxabs'] = float(np.abs(a[k].astype(np.float64) - b[k].astype(np.float64)).max())
        else:
            row[k + '_shape'] = (a[k].shape, b[k].shape)
    hd.append(row)
out['head'] = hd; out['n_head'] = (len(hd), len(glob.glob(str(fdir / f'clouds/head_{ident}_*.npz'))))
print(json.dumps(out, indent=1, default=str))
