"""Scheduler of the EXT360 RAW re-render (render_rawframes_v1.py) + summary + post-use cleanup.
  plan                                   chunks (scene-grouped) of the 359 panel identities
  run --gpus 4,6,7 --jobs-per-gpu N      launches chunks on GPU 4/6/7 only, >= 14 GiB free checked before every launch
                                         (another user's jobs come and go), CUDA_VISIBLE_DEVICES set per job; waits; summary
  summary [--dir D]                      aggregates D/*.json -> D/summary.json (key-match rate, recovered / unrecovered, bytes);
                                         D = frames_r1 (standalone render, default) or frames_every_r1 (EVERY re-capture extraction)
  cleanup --readout-validation FILE [--dir D]  AFTER the RAW read-out is validated: deletes D/*.npz (transient), keeps every
                                         per-episode json, writes frames_r1/deletion_manifest.json (path, sha256, bytes)
Outputs only inside this package."""
import argparse
import collections
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
H = Path(__file__).resolve().parent
PUB = H.parent
PANEL = PUB / 'bare_understanding_actual_clusters_ext360_20261011_r1/panel.json'
PY = PUB.parent / 'physbench_envs/envs/physbench-objectnav-habitat39/bin/python'
OUT = H / 'frames_r1'
MIN_FREE = 14336


def panel_ids():
    panel = json.loads(PANEL.read_text()); sc = {}
    for p in panel:
        sc[p['identity']] = p['scene']
    return sc


def plan(chunk=10):
    sc = panel_ids(); by = collections.defaultdict(list)
    for i, s in sorted(sc.items(), key=lambda t: (t[1], t[0])):
        by[s].append(i)
    chunks, cur = [], []
    for s in sorted(by):
        if cur and len(cur) + len(by[s]) > chunk:
            chunks.append(cur); cur = []
        cur += by[s]
    if cur:
        chunks.append(cur)
    assert sum(len(c) for c in chunks) == len(sc) == 359
    return chunks


def free_mib(g):
    return int(subprocess.check_output(['nvidia-smi', f'--id={g}', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True).strip())


def summary(out=None):
    out = Path(out) if out else OUT
    rows = [json.loads(p.read_text()) for p in sorted(out.glob('*.json')) if p.name not in ('summary.json', 'deletion_manifest.json')]
    errs = sorted(p.name for p in out.glob('*.error.txt'))
    s = dict(episodes=len(rows), validated=sum(r['validated'] for r in rows), errors=errs,
             frames=sum(r['stats']['frames'] for r in rows), key_equal=sum(r['stats']['key_equal'] or 0 for r in rows), pose_equal=sum(r['stats']['pose_equal'] or 0 for r in rows),
             sources=dict(collections.Counter(r.get('source', 'standalone_render') for r in rows)),
             key_equal_direct=sum(r['stats'].get('key_equal_direct', r['stats']['key_equal']) for r in rows),
             frames_recovered=sum(len(r['stats'].get('recovered', [])) for r in rows), frames_unrecovered=sum(len(r['stats'].get('unrecovered', [])) for r in rows),
             attempt_frames_unrecovered=sum(sum(u['attempt_frame'] for u in r['stats'].get('unrecovered', [])) for r in rows),
             attempts=sum(len(r['attempts']) for r in rows), zplusm_rejected_attempts=sum(r['cross_checks']['rejected_attempts'] for r in rows),
             rolled_back_merges=sum(r['cross_checks']['rolled_back_merges'] for r in rows),
             rgb_membership_min=min((r['cross_checks']['rgb_colour_membership_min'] for r in rows if r['cross_checks']['rgb_colour_membership_min'] is not None), default=None),
             frames_bytes=sum(r['frames_bytes'] for r in rows), seconds=sum(r['seconds'] for r in rows), not_validated=[r['identity'] for r in rows if not r['validated']])
    s['key_match_rate'] = s['key_equal'] / s['frames'] if s['frames'] else None
    s['complete'] = s['episodes'] == 359 and s['validated'] == 359 and not errs
    (out / 'summary.json').write_text(json.dumps(s, indent=1)); print(json.dumps(s, indent=1))
    return s


def run(gpus, per_gpu):
    OUT.mkdir(exist_ok=True); logs = H / 'logs'; logs.mkdir(exist_ok=True)
    todo = [c for c in plan() if not all((OUT / f'{i}.json').exists() for i in c)]
    active = []
    while todo or active:
        for item in list(active):
            if item[0].poll() is not None:
                item[2].close(); active.remove(item)
        for g in gpus:
            n = sum(1 for x in active if x[1] == g)
            if todo and n < per_gpu and free_mib(g) >= MIN_FREE:
                ids = todo.pop(0); tag = f'chunk_{ids[0][:8]}_g{g}_{int(time.time())}'
                f = (logs / f'{tag}.log').open('x')
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), MAGNUM_LOG='quiet', HABITAT_SIM_LOG='quiet', PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='2')
                p = subprocess.Popen([str(PY), '-B', str(H / 'render_rawframes_v1.py'), '--out', str(OUT), '--ids', ','.join(ids)], env=env, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
                active.append((p, g, f)); time.sleep(5)
        time.sleep(10)
    return summary()


def cleanup(validation, out=None):
    out = Path(out) if out else OUT
    v = json.loads(Path(validation).read_text())
    assert v.get('passed') is True and v.get('arm') == 'raw' and v.get('episodes') == 359, 'RAW read-out not validated on all 359 episodes'
    man = out / 'deletion_manifest.json'; assert not man.exists()
    files = []
    for p in sorted(out.glob('*.npz')):
        j = json.loads((out / (p.stem + '.json')).read_text())
        assert j['frames_sha256'] == __import__('hashlib').sha256(p.read_bytes()).hexdigest()
        files.append(dict(path=str(p), sha256=j['frames_sha256'], bytes=p.stat().st_size))
    man.write_text(json.dumps(dict(rule='transient RAW frames deleted after the validated RAW read-out', readout_validation=str(validation), deleted=files,
                                   bytes=sum(f['bytes'] for f in files), t=time.time()), indent=1))
    for f in files:
        Path(f['path']).unlink()
    print(json.dumps(dict(deleted=len(files), gib=round(sum(f['bytes'] for f in files) / 2 ** 30, 2))))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['plan', 'run', 'summary', 'cleanup'])
    ap.add_argument('--gpus', default='4,6,7'); ap.add_argument('--jobs-per-gpu', type=int, default=2); ap.add_argument('--readout-validation'); ap.add_argument('--dir')
    a = ap.parse_args()
    if a.mode == 'plan':
        c = plan(); print(json.dumps(dict(chunks=len(c), sizes=[len(x) for x in c]), indent=1))
    elif a.mode == 'run':
        gp = [int(x) for x in a.gpus.split(',')]; assert set(gp) <= {4, 6, 7}, 'habitat only on GPU 4 / 6 / 7'
        s = run(gp, a.jobs_per_gpu); sys.exit(0 if s['complete'] else 1)
    elif a.mode == 'summary':
        summary(a.dir)
    else:
        cleanup(a.readout_validation, a.dir)
