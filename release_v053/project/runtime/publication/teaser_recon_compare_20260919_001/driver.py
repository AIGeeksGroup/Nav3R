"""Sequential driver: pick an idle GPU in {4,5,6,7}, then run stream3r/run.py, nav3r/run.py and
render_frames.py inside a read-only bubblewrap sandbox (only this run directory is writable).
status.json is updated after every step; done.json marks completion."""
import json, os, subprocess, sys, time
from pathlib import Path
ROOT = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814')
RUN = Path(__file__).resolve().parent
PY = str(ROOT/'runtime/physbench_envs/envs/physbench-nav3r-reconstruction/bin/python')
ALLOWED = [4, 5, 6, 7]
status = dict(steps=[], started=time.strftime('%Y-%m-%d %H:%M:%S'))
def save(): (RUN/'status.json').write_text(json.dumps(status, indent=2))


def pick():
    out = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free,utilization.gpu', '--format=csv,noheader,nounits']).decode()
    rows = [[int(v) for v in line.split(',')] for line in out.strip().splitlines()]
    ok = [r for r in rows if r[0] in ALLOWED and r[1] > 40000 and r[2] < 10]
    ok.sort(key=lambda r: (r[2], -r[1]))
    return (ok[0][0] if ok else None), rows


for attempt in range(120):
    gpu, rows = pick()
    if gpu is not None: break
    status['waiting_for_idle_gpu'] = rows; save(); time.sleep(30)
else:
    status['error'] = 'no idle GPU among 4-7 within 60 min'; save(); sys.exit(1)
status.update(gpu=gpu, gpu_state_at_launch=rows); save()
for n in ['cache', 'tmp']: (RUN/n).mkdir(exist_ok=True)
env = dict(os.environ)
env.update({'CUDA_VISIBLE_DEVICES': str(gpu), 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID', 'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONUNBUFFERED': '1',
            'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
            'XDG_CACHE_HOME': str(RUN/'cache'), 'TORCH_HOME': str(RUN/'cache/torch'), 'HF_HOME': str(RUN/'cache/hf'),
            'CUDA_CACHE_PATH': str(RUN/'cache/cuda'), 'TRITON_CACHE_DIR': str(RUN/'cache/triton'), 'TMPDIR': str(RUN/'tmp')})
for name, script in [('stream3r', RUN/'stream3r/run.py'), ('nav3r', RUN/'nav3r/run.py'), ('render', RUN/'render_frames.py')]:
    cmd = ['/usr/bin/bwrap', '--unshare-net', '--ro-bind', '/', '/', '--bind', str(RUN), str(RUN), '--dev-bind', '/dev', '/dev', '--proc', '/proc',
           '--chdir', str(ROOT/'code'), '--', PY, '-B', str(script)]
    t = time.time()
    with open(RUN/f'{name}.log', 'wb') as log:
        rc = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
    status['steps'].append(dict(step=name, returncode=rc, seconds=round(time.time() - t, 1))); save()
    if rc:
        status['error'] = f'{name} failed with code {rc}'; save(); sys.exit(rc)
status['done'] = True; save(); (RUN/'done.json').write_text(json.dumps(dict(finished=time.strftime('%Y-%m-%d %H:%M:%S'))))
