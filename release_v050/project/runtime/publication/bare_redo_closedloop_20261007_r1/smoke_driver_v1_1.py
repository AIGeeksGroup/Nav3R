"""v1_1: uses run_redo_closedloop_v1_1.py and redo_closedloop_validate_v1_1.py; log tests/smoke_driver_v1_1.json.
Sequential smoke of the REDO closed loop: ONE smoke shard at a time (E1 -> head_q_dec -> p3mh), each on one of GPUs 4/6/7
chosen right before launch: free >= 14 GB (nvidia-smi) and, to avoid starving the train-capture scheduler that packs these
cards, preferring a card where our smoke fits under that scheduler's recorded other-user peak (its budget then does not
change).  Then: validator (--smoke) and the analysis script in partial / placeholder mode on the smoke records.
Usage: smoke_driver_v1.py --indices 367,361 [--arms E1,head_q_dec,p3mh] [--wait-min 90]   (log: tests/smoke_driver_v1.json)"""
import json, subprocess, sys, time
from pathlib import Path

sys.dont_write_bytecode = True
P = Path(__file__).resolve().parent; R = P.parents[1]
CAP_STATUS = R / 'publication/bare_redo_train_capture_20261007_r1/scheduler_status.json'   # read-only
SMOKE_MIB = {'E1': 5000, 'head_q_dec': 4800, 'p3mh': 11800}
MIN_FREE = 14336
PY = sys.executable


def cards():
    raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free,memory.used,memory.total', '--format=csv,noheader,nounits'], text=True)
    return {int(l.split(',')[0]): dict(zip(('free', 'used', 'total'), map(int, l.split(',')[1:]))) for l in raw.splitlines()}


def capture_headroom(cs):
    """per GPU: capture scheduler's other-user peak (2 h window) minus the current non-capture usage (None if unknown)."""
    try:
        s = json.loads(CAP_STATUS.read_text()); now = time.time()
        ours = (s.get('gpu_samples') or [{}])[-1].get('ours', {})
        out = {}
        for g in (4, 6, 7):
            hist = [x[1] for x in s.get('other_hist', {}).get(str(g), []) if now - x[0] <= 7200]
            if not hist: out[g] = None; continue
            out[g] = max(hist) - max(0, cs[g]['used'] - int(ours.get(str(g), 0)))
        return out
    except Exception:
        return {g: None for g in (4, 6, 7)}


def pick(arm):
    cs = cards(); hr = capture_headroom(cs)
    ok = [g for g in (4, 6, 7) if cs[g]['free'] >= MIN_FREE]
    if not ok: return None, cs, hr
    g = sorted(ok, key=lambda g: (-(hr[g] is not None and hr[g] >= SMOKE_MIB[arm]), -cs[g]['free']))[0]
    return g, cs, hr


def main():
    idx = sys.argv[sys.argv.index('--indices') + 1]
    arms = (sys.argv[sys.argv.index('--arms') + 1] if '--arms' in sys.argv else 'E1,head_q_dec,p3mh').split(',')
    wait_min = float(sys.argv[sys.argv.index('--wait-min') + 1]) if '--wait-min' in sys.argv else 90
    log = dict(indices=idx, arms=arms, runs=[], started=time.time())
    out = P / 'tests' / 'smoke_driver_v1_1.json'
    for arm in arms:
        for attempt in range(2):
            t0 = time.time(); g = None
            while g is None and time.time() - t0 < wait_min * 60:
                g, cs, hr = pick(arm)
                if g is None: time.sleep(60)
            if g is None:
                log['runs'].append(dict(arm=arm, status='no_gpu_with_14GB_free')); break
            before = set(p.name for p in (P / 'runs').glob(f'smoke_{arm}_*')) if (P / 'runs').exists() else set()
            ent = dict(arm=arm, gpu=g, attempt=attempt, free_mib_at_launch=cs[g]['free'], capture_headroom_mib=hr.get(g), smoke_mib=SMOKE_MIB[arm], t_start=time.time())
            p = subprocess.run([PY, str(P / 'run_redo_closedloop_v1_1.py'), 'smoke', '--arm', arm, '--gpu', str(g), '--indices', idx], capture_output=True, text=True)
            new = sorted(set(x.name for x in (P / 'runs').glob(f'smoke_{arm}_*')) - before)
            ent.update(rc=p.returncode, t_end=time.time(), minutes=round((time.time() - ent['t_start']) / 60, 1), run_dir=new, tail=(p.stdout + p.stderr)[-1500:])
            oom = False
            for d in new:
                txt = ''.join(f.read_text(errors='replace')[-20000:] for f in [P / 'runs' / d / 'navigation.log'] + list((P / 'runs' / d).glob('rollout/*.stderr.log')) if f.exists())
                oom |= any(s in txt for s in ('out of memory', 'OutOfMemoryError', 'cudaErrorMemoryAllocation'))
            ent['oom'] = oom; log['runs'].append(ent); out.write_text(json.dumps(log, indent=1))
            if p.returncode == 0 or not oom: break
    v = subprocess.run([PY, str(P / 'redo_closedloop_validate_v1_1.py'), '--smoke', '--json', str(P / 'tests/smoke_validate_v1_1.json')], capture_output=True, text=True)
    log['validate_rc'] = v.returncode; log['validate_tail'] = v.stdout[-3000:] + v.stderr[-1500:]
    a = subprocess.run([PY, str(P / 'redo_closedloop_compare_v1.py'), str(P / 'tests/smoke_compare_v1_1.json'), str(P / 'tests/smoke_compare_v1_1.md'), '--partial', '--runs', 'runs/smoke_*',
                        '--allow-placeholder', '--validation', str(P / 'tests/smoke_validate_v1_1.json')], capture_output=True, text=True)
    log['compare_rc'] = a.returncode; log['compare_tail'] = (a.stdout + a.stderr)[-3000:]
    log['finished'] = time.time(); out.write_text(json.dumps(log, indent=1))
    return int(any(r.get('rc') != 0 for r in log['runs']) or v.returncode != 0 or a.returncode != 0)


if __name__ == '__main__':
    sys.exit(main())
