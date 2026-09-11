"""Pinned SSH; exclusive creation; a read-only-root bwrap inference job."""
from pathlib import Path
import argparse, base64, json, shlex
import paramiko

LOCAL = Path(__file__).resolve().parent
REPO = LOCAL.parents[3]
ROOT = '/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814'
REMOTE = ROOT + '/runtime/publication/v025_cc_full_export_20260905_003'
PYTHON = ROOT + '/runtime/physbench_envs/envs/physbench-nav3r-reconstruction/bin/python'

def connect():
    c=paramiko.SSHClient()
    c.load_host_keys(str(REPO/'runtime/physbench_transfer/known_hosts'))
    c.set_missing_host_key_policy(paramiko.RejectPolicy())
    c.connect('52.35.36.139',port=49222,username='gaomingju',
              key_filename=str(REPO/'.ssh/id_ed25519_h100'),look_for_keys=False,allow_agent=False,timeout=30)
    return c

def run(c, script):
    cmd='python3 -B -c '+shlex.quote('import base64;exec(base64.b64decode('+repr(base64.b64encode(script.encode()).decode())+'))')
    _,out,err=c.exec_command(cmd,timeout=45)
    s=out.read().decode();e=err.read().decode();status=out.channel.recv_exit_status()
    print(s, end='');print(e, end='')
    if status:raise RuntimeError('remote status '+str(status))
    return s

def main():
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['launch','status','download']);args=ap.parse_args()
    c=connect()
    try:
        if args.action=='launch':
            # mkdir fails if anything already occupies this exact target. Never reuse or overwrite.
            run(c, f"from pathlib import Path\np=Path({REMOTE!r})\np.mkdir(mode=0o700,exist_ok=False)\nprint(p)")
            s=c.open_sftp()
            try:
                with s.file(REMOTE+'/export_full.py','wx') as f:
                    f.write((LOCAL/'export_full.py').read_bytes())
            finally:s.close()
            script=f'''
from pathlib import Path
import json,os,subprocess
p=Path({REMOTE!r})
for n in ['cache','cache/torch','cache/hf','cache/cuda','cache/triton','cache/mpl','cache/numba','tmp']:
 (p/n).mkdir(exist_ok=False)
env=dict(os.environ)
env.update({{'PYTHONDONTWRITEBYTECODE':'1','CUDA_VISIBLE_DEVICES':'7','CUDA_DEVICE_ORDER':'PCI_BUS_ID',
 'XDG_CACHE_HOME':str(p/'cache'),'TORCH_HOME':str(p/'cache/torch'),'HF_HOME':str(p/'cache/hf'),
 'CUDA_CACHE_PATH':str(p/'cache/cuda'),'TRITON_CACHE_DIR':str(p/'cache/triton'),
 'MPLCONFIGDIR':str(p/'cache/mpl'),'NUMBA_CACHE_DIR':str(p/'cache/numba'),'TMPDIR':str(p/'tmp'),
 'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','PYTHONUNBUFFERED':'1',
 'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}})
cmd=['/usr/bin/bwrap','--die-with-parent','--unshare-net','--ro-bind','/','/',
     '--bind',str(p),str(p),'--dev-bind','/dev','/dev','--proc','/proc',
     '--chdir',{ROOT+'/code'!r},'--',{PYTHON!r},'-B',str(p/'export_full.py')]
# nohup-like independent child: no user-visible terminal, no existing log reused.
# Omit --die-with-parent for the detached persistent job itself.
cmd.remove('--die-with-parent')
with open(p/'run.log','xb') as log:
 proc=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                       env=env,start_new_session=True,close_fds=True)
info={{'pid':proc.pid,'remote_dir':str(p),'command':cmd,'only_writable_host_directory':str(p)}}
with open(p/'launch.json','x') as f:json.dump(info,f,indent=2)
print(json.dumps(info))
'''
            result=run(c,script)
            with open(LOCAL/'launch_receipt.json','x',encoding='utf-8') as f:f.write(result)
        elif args.action=='status':
            run(c,f'''
from pathlib import Path
p=Path({REMOTE!r})
for n in ['completion.json','failure.json']:
 f=p/n
 if f.exists():print(n, f.read_text())
f=p/'run.log'
if f.exists():print('LOG_TAIL',f.read_text(errors='replace')[-6500:])
print('TOP_FILES',[(f.name,f.stat().st_size) for f in p.iterdir() if f.is_file()])
''')
        else:
            s=c.open_sftp()
            try:
                out=LOCAL/'remote_outputs';out.mkdir(exist_ok=False)
                for n in ['full_predictions.npz','export_manifest.json','source_manifest_before.json',
                          'source_manifest_after.json','completion.json','launch.json','run.log']:
                    s.get(REMOTE+'/'+n,str(out/n));print('DOWNLOADED',n,(out/n).stat().st_size)
            finally:s.close()
    finally:c.close()

if __name__=='__main__':main()
