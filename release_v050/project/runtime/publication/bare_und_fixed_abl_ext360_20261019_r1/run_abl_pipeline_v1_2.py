"""v1.2 (2026-10-19): = run_abl_pipeline_v1_1.py running replay_abl_v1_2.py (every_pairs restricted to validated episodes), default
tag v1_2_r1 (-> arms/every_v1_2_r1).
--- v1.1 docstring ---
v1.1 (2026-10-19): = run_abl_pipeline.py (sha 57c7eaa5...) for the EVERY arm only, with replay_abl_v1_1.py / validate_abl_v1_1.py
(re-capture natives are a diagnostic), default tag v1_1_r1 (-> arms/every_v1_1_r1).  Other arms: frozen run_abl_pipeline.py.
--- v1 docstring ---
EXT360 fixed-trajectory understanding ablations (2026-10-19): one arm end to end, in a FRESH output directory per arm.
Pattern of the published run_pipeline.py (sha 252f2981...): pins frozen -> GPU5 sharded replay (replay_abl.py, one --out per
shard) -> merge (ext_common.merge_replay, byte copy) -> validation (validate_abl.validate) -> CPU scoring with the UNCHANGED
copy of the published score_actual.py (sha a789d580..., the version that produced scores_actual_r2) with --skip-point-sets.
Panel = the published EXT360 panel (2040 states, sha 0a6c0571...).  --smoke runs a few identities in one shard and scores them
on a sub-panel (engineering smoke only, never analysed).
Usage: run_abl_pipeline.py --arm ARM [--nshards 8] [--tag r1] [--smoke ID,ID] [--min-free-mib-per-shard 4200]"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

sys.dont_write_bytecode = True
H = Path(__file__).resolve().parent
sys.path.insert(0, str(H))
import abl_common as A  # noqa: E402
import ext_common as EXT  # noqa: E402
import validate_abl_v1_1 as V  # noqa: E402  (v1.1)

LOCAL = ('abl_common.py', 'replay_abl_v1_2.py', 'validate_abl_v1_1.py', 'run_abl_pipeline_v1_2.py', 'every_natives_v1_1.py', 'ext_common.py', 'score_actual.py')


def sha(p):
    return A.sha(p)


def gpu5_free():
    return int(subprocess.check_output(['nvidia-smi', '--id=5', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True).strip())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--arm', required=True, choices=['every']); ap.add_argument('--nshards', type=int, default=8)
    ap.add_argument('--tag', default='v1_2_r1'); ap.add_argument('--smoke', default=''); ap.add_argument('--min-free-mib-per-shard', type=int, default=4200)
    ap.add_argument('--rawframes', default=str(A.RAWFRAMES / 'frames_r1')); ap.add_argument('--every-runs', default=str(A.EVERYPKG / 'runs/*_chunk*'))
    a = ap.parse_args()
    base = H / 'arms' / (f'smoke_{a.arm}_{a.tag}' if a.smoke else f'{a.arm}_{a.tag}')
    base.mkdir(parents=True, exist_ok=False)
    st = base / 'status.json'; status = dict(stage='initializing', arm=a.arm, pid=os.getpid(), started=time.time(), smoke=bool(a.smoke))

    def save():
        st.write_text(json.dumps(status, indent=2))
    save()
    try:
        panel = json.loads(A.PANEL.read_text()); assert sha(A.PANEL) == A.PINS[str(A.PANEL)]
        allids = sorted({p['identity'] for p in panel})
        ids = [i for i in a.smoke.split(',') if i] if a.smoke else allids
        assert set(ids) <= set(allids), 'smoke ids must be panel identities'
        nsh = 1 if a.smoke else a.nshards
        pins = {str(H / f): sha(H / f) for f in LOCAL}; pins.update(A.check_pins())
        if A.ARMS[a.arm]['kind'] == 'raw':
            for d in [Path(x) for x in a.rawframes.split(',') if x]:
                pins[f'rawframes_summary:{d}'] = sha(d / 'summary.json') if (d / 'summary.json').exists() else None
        (base / 'freeze.json').write_text(json.dumps(dict(pins=pins, panel=str(A.PANEL), panel_states=len(panel), episodes=len(ids), arm=a.arm,
                                                          nav_arm=A.ARMS[a.arm]['nav_arm'], gpu=5, nshards=nsh, rawframes=a.rawframes, every_runs=a.every_runs), indent=2))
        free = gpu5_free(); assert free >= a.min_free_mib_per_shard * nsh, f'GPU5 free {free} MiB < {a.min_free_mib_per_shard * nsh} MiB'
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='5', PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
        for p, h in pins.items():
            if h is not None and not p.startswith('rawframes_summary:') and Path(p).exists():
                assert sha(p) == h, ('pinned file drifted', p)
        rep = base / 'replay'; rep.mkdir(); kids = []
        for k in range(nsh):
            cmd = [sys.executable, '-B', str(H / 'replay_abl_v1_2.py'), '--arm', a.arm, '--route', 'ext360', '--panel', str(A.PANEL), '--components', str(A.READOUT / 'components.json'),
                   '--out', str(rep / f'shard{k:02d}'), '--episodes', ','.join(ids), '--shard', str(k), '--nshards', str(nsh), '--rawframes', a.rawframes, '--every-runs', a.every_runs]
            f = (rep / f'shard{k:02d}.log').open('x'); kids.append((subprocess.Popen(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL), f))
        status.update(stage='replay_running', child_pids=[c.pid for c, _ in kids], episodes=len(ids), shards=nsh, gpu5_free_at_start=free); save()
        rcs = [c.wait() for c, _ in kids]
        for _, f in kids:
            f.close()
        assert all(rc == 0 for rc in rcs), f'replay failed: {rcs}'
        merge = EXT.merge_replay(rep, nsh); merge['arm_episodes'] = V.merge_arm_episodes(rep, nsh)
        validation = V.validate(rep / 'merged', panel, ids, a.arm)
        (base / 'validation.json').open('x').write(json.dumps(dict(validation, merge=merge), indent=2))
        status.update(stage='validated', validation={k: v for k, v in validation.items() if k != 'route'}); save()
        score_panel = A.PANEL; scenes = EXT.N_SCENES
        if a.smoke:
            sub = [p for p in panel if p['identity'] in set(ids)]; score_panel = base / 'smoke_panel.json'; score_panel.write_text(json.dumps(sub, indent=1))
            scenes = len({p['scene'] for p in sub})
        status.update(stage='cpu_scoring'); save()
        with (base / 'scoring.log').open('x') as f:
            subprocess.run([sys.executable, '-B', str(H / 'score_actual.py'), '--route', 'ext360', '--panel', str(score_panel), '--replay', str(rep / 'merged'),
                            '--out', str(base / 'scores'), '--expect-scenes', str(scenes), '--skip-point-sets'], stdout=f, stderr=subprocess.STDOUT, check=True)
        status.update(stage='complete', finished=time.time()); save()
    except Exception:
        status.update(stage='blocked', error=traceback.format_exc(), finished=time.time()); save(); raise


if __name__ == '__main__':
    main()
