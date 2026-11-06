"""Run score_active_ref_v1.py over every validated run dir of the given packages (read-only), outputs under OUT.
Usage: run_rescore_v1.py OUT PKG [PKG ...]   (GPUs 4/6/7, <= PER_GPU jobs each, >= 6000 MiB free at launch)"""
import json, os, subprocess, sys, time
from pathlib import Path

PUB = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication')
PY = PUB.parent / 'physbench_envs/envs/physbench-objectnav-habitat39/bin/python'
HERE = Path(__file__).resolve().parent
GPUS = (4, 6, 7); PER_GPU = int(os.environ.get('PER_GPU', '2')); MIN_FREE = 6000
sys.path.insert(0, str(PUB / 'bare_active_osg_ext360_20261011_r1'))
import ext360_common as CB  # noqa: E402  (validated_complete_ids: read-only)


def free():
    o = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'], text=True)
    return {int(a): int(b) for a, b in (l.split(',') for l in o.strip().splitlines())}


def main():
    out = Path(sys.argv[1]).resolve(); pkgs = [Path(p).resolve() for p in sys.argv[2:]]
    out.mkdir(parents=True, exist_ok=True)
    todo = []
    for pkg in pkgs:
        for arm in ('E1', 'e1p1'):
            for d in sorted(p for p in (pkg / arm / 'runs').iterdir() if p.is_dir()):
                if CB.validated_complete_ids(d):
                    o = out / pkg.name / arm / d.name
                    if not (o / 'complete.json').exists():
                        assert not o.exists(), ('half-written output; inspect', o)
                        todo.append((d, o))
    total = len(todo); active = []; failed = []; done = 0
    status = out / f'controller_status_{os.getpid()}.json'
    while todo or active:
        for j in list(active):
            rc = j['p'].poll()
            if rc is None: continue
            j['log'].close(); active.remove(j)
            if rc != 0 or not (j['o'] / 'complete.json').exists(): failed.append(str(j['d']))
            else: done += 1
        if failed: todo = []
        fr = free()
        for g in GPUS:
            while todo and sum(j['g'] == g for j in active) < PER_GPU and fr.get(g, 0) >= MIN_FREE:
                d, o = todo.pop(0); o.parent.mkdir(parents=True, exist_ok=True)
                log = (o.parent / (o.name + '.log')).open('x')
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
                p = subprocess.Popen([str(PY), '-B', str(HERE / 'score_active_ref_v1.py'), '--run', str(d), '--gpu', str(g), '--out', str(o)],
                                     env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                active.append(dict(p=p, log=log, d=d, o=o, g=g)); fr[g] -= MIN_FREE
        status.write_text(json.dumps(dict(total=total, done=done, active=len(active), pending=len(todo), failed=failed, updated=time.time())))
        if todo or active: time.sleep(20)
    status.write_text(json.dumps(dict(total=total, done=done, active=0, pending=0, failed=failed, finished=time.time(), stage='complete' if not failed else 'failed')))


if __name__ == '__main__':
    main()
