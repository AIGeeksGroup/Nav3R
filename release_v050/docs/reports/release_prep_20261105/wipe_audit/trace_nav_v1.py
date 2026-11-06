"""Run ONE production Nav3R (e1p1) episode under strace and log every file it opens.
Reads the frozen package; writes only under the OUT directory and a new /dev/shm tag."""
import importlib.util, json, subprocess, sys, time
from pathlib import Path

sys.dont_write_bytecode = True
R = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime')
PKG = R / 'publication/bare_redo_closedloop_c1000_e1p1_20261011_r1'
OUT = Path(sys.argv[1]); identity = sys.argv[2]; gpu = int(sys.argv[3]); tag = 'wipe_trace_' + OUT.name
sys.path.insert(0, str(PKG))
spec = importlib.util.spec_from_file_location('sched', PKG / 'run_redo_closedloop_e1p1_v1.py')
S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
eps = S.episodes()
idx = [i for i, e in enumerate(eps) if e['identity_sha256'] == identity]
assert len(idx) == 1, idx
c = S.cfg()
for k, h in c['code_sha256'].items():
    assert S.sha((S.CODE / k) if '/' in k else (S.P / k)) == h, k
S.verify_components(c)
out0, env, text, prov, flags = S.config('e1p1', gpu, tag)
old = str(out0)
env = {k: v.replace(old, str(OUT)) for k, v in env.items()}
OUT.mkdir(parents=True, exist_ok=False)
cmd = ['bash', '-s', '--', 'nav3r_zplusm_mtu3d', prov['adapter_checkpoint'], str(gpu), str(idx[0]), 'rollout']
st = ['strace', '-f', '-qq', '--seccomp-bpf', '-e', 'trace=open,openat,execve,chdir', '-e', 'status=successful', '-o', str(OUT / 'strace.log')]
(OUT / 'launch.json').write_text(json.dumps(dict(index=idx[0], identity=identity, command=cmd, gpu=gpu, started=time.time()), indent=1))
with (OUT / 'navigation.log').open('x') as log:
    p = subprocess.Popen(st + cmd, env=env, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT)
    p.communicate(text.encode())
subprocess.run(['rm', '-rf', str(S.SHM / tag)])
(OUT / 'completion.json').write_text(json.dumps(dict(exit_code=p.returncode, finished=time.time()), indent=1))
print('exit', p.returncode)
