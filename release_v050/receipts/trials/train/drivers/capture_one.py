"""Run ONE train-capture episode from the restored tree with the production capture scheduler's own config() (same pattern as restore_test/gate_nav_v1.py).
Only the output directory differs from the production shard(): it is moved to the trial folder, so nothing is written into the restored tree.
Usage: capture_one.py OUT INDEX GPU"""
import importlib.util, json, subprocess, sys, time
from pathlib import Path

sys.dont_write_bytecode = True
R = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime')
PKG = R / 'publication/bare_redo_train_capture_20261007_r1'
OUT = Path(sys.argv[1]); idx = int(sys.argv[2]); gpu = int(sys.argv[3]); tag = 'trial_train_' + OUT.name
sys.path.insert(0, str(PKG))
spec = importlib.util.spec_from_file_location('sched', PKG / 'run_redo_capture_v1.py')
S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
c = S.cfg()
n = 0
for k, h in c['code_sha256'].items():   # same checks as shard()
    if k.startswith('head:'): assert S.sha(c['arms'][k[5:]]['head_checkpoint']) == h, k
    elif k.startswith('p1:'): _, a_, kk = k.split(':'); assert S.sha(c['arms'][a_]['p1'][kk]) == h, k
    elif '/' in k: assert S.sha(S.CODE / k) == h, k
    else: assert S.sha(S.P / k) == h, k
    n += 1
print('code sha checks passed', n, flush=True)
eps = S.episodes(); print('episode', eps[idx]['identity_sha256'], eps[idx]['scene_id'], eps[idx]['object_category'], flush=True)
out0, env, text, prov, flags = S.config('cap_train', gpu, tag)
old = str(out0)
env = {k: v.replace(old, str(OUT)) for k, v in env.items()}
assert old not in text
OUT.mkdir(parents=True, exist_ok=False)
policy = c['arms']['cap_train']['policy']; assert policy == 'nav3r_zplusm_mtu3d'
cmd = ['bash', '-s', '--', policy, prov['adapter_checkpoint'], str(gpu), str(idx), 'rollout']
(OUT / 'launch.json').write_text(json.dumps(dict(index=idx, identity=eps[idx]['identity_sha256'], command=cmd, gpu=gpu, started=time.time()), indent=1))
with (OUT / 'navigation.log').open('x') as log:
    p = subprocess.Popen(cmd, env=env, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT)
    p.communicate(text.encode())
subprocess.run(['rm', '-rf', str(S.SHM / tag)])
(OUT / 'completion.json').write_text(json.dumps(dict(exit_code=p.returncode, finished=time.time()), indent=1))
print('exit', p.returncode, flush=True)
sys.exit(p.returncode)
