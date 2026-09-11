"""Only a new isolated output directory is writable on the remote host."""
from pathlib import Path
import argparse, importlib.util, json

LOCAL=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('pinned_ssh',LOCAL.parents[1]/'figure_candidates/v025_reconstruction_full_outputs_003/remote_job.py')
ssh=importlib.util.module_from_spec(spec);spec.loader.exec_module(ssh)
PREVIOUS=ssh.ROOT+'/runtime/publication/teaser_stream3r_20260906_002'
REMOTE=ssh.ROOT+'/runtime/publication/teaser_zplusm_dense_20260906_003'

def main():
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['inspect','launch','status','download']);a=ap.parse_args()
    c=ssh.connect()
    try:
        if a.action=='inspect':
            ssh.run(c,f"""
from pathlib import Path
import subprocess,json
print(subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.total,memory.used,utilization.gpu','--format=csv,noheader']).decode())
print('BWRAP',Path('/usr/bin/bwrap').exists())
print('PREVIOUS',Path({PREVIOUS!r},'completion.json').read_text())
print('TARGET_ALREADY_EXISTS',Path({REMOTE!r}).exists())
""")
        elif a.action=='launch':
            ssh.run(c,f"""
from pathlib import Path
import subprocess
p=Path({REMOTE!r})
assert p.parent==Path({ssh.ROOT+'/runtime/publication'!r}) and p.name=='teaser_zplusm_dense_20260906_003'
gpu=subprocess.check_output(['nvidia-smi','-i','7','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits']).decode().strip().split(',')
assert int(gpu[0])<1000 and int(gpu[1])<5,('GPU 7 is busy',gpu)
p.mkdir(mode=0o700,exist_ok=False)
for name in ['tmp','cache']:(p/name).mkdir()
""")
            s=c.open_sftp()
            try:
                with s.file(REMOTE+'/export_dense.py','wx') as f:f.write((LOCAL/'export_dense.py').read_bytes())
            finally:s.close()
            result=ssh.run(c,f"""
from pathlib import Path
import subprocess,os,json
p=Path({REMOTE!r});env=dict(os.environ)
env.update({{'PYTHONDONTWRITEBYTECODE':'1','CUDA_VISIBLE_DEVICES':'7','CUDA_DEVICE_ORDER':'PCI_BUS_ID',
 'XDG_CACHE_HOME':str(p/'cache'),'TORCH_HOME':str(p/'cache/torch'),'HF_HOME':str(p/'cache/hf'),
 'CUDA_CACHE_PATH':str(p/'cache/cuda'),'TRITON_CACHE_DIR':str(p/'cache/triton'),
 'MPLCONFIGDIR':str(p/'cache/mpl'),'NUMBA_CACHE_DIR':str(p/'cache/numba'),'TMPDIR':str(p/'tmp'),
 'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','PYTHONUNBUFFERED':'1',
 'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}})
cmd=['/usr/bin/bwrap','--unshare-net','--ro-bind','/','/','--bind',str(p),str(p),
 '--dev-bind','/dev','/dev','--proc','/proc','--chdir',{ssh.ROOT+'/code'!r},'--',{ssh.PYTHON!r},'-B',str(p/'export_dense.py')]
with open(p/'run.log','xb') as log:
 proc=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True,close_fds=True)
info={{'pid':proc.pid,'command':cmd,'only_writable_host_directory':str(p)}}
with open(p/'launch.json','x') as f:json.dump(info,f,indent=2)
print(json.dumps(info))
""")
            (LOCAL/'launch_receipt.json').write_text(result)
        elif a.action=='status':
            ssh.run(c,f"""
from pathlib import Path
p=Path({REMOTE!r})
for n in ['completion.json','failure.json']:
 f=p/n
 if f.exists():print(n,f.read_text())
f=p/'run.log'
if f.exists():print('TAIL',f.read_text(errors='replace')[-3500:])
""")
        else:
            out=LOCAL/'data';out.mkdir(exist_ok=True)
            s=c.open_sftp()
            try:
                files=['completion.json','manifest.json','original_before.json','original_after.json','launch.json','run.log']
                files+=['dense/'+x.filename for x in s.listdir_attr(REMOTE+'/dense') if x.filename.endswith('.npz')]
            finally:s.close()
            (out/'dense').mkdir(exist_ok=True)
            from concurrent.futures import ThreadPoolExecutor
            def batch(names):
                s=c.open_sftp()
                try:
                    for n in names:
                        if not (out/n).exists():s.get(REMOTE+'/'+n,str(out/n))
                finally:s.close()
            with ThreadPoolExecutor(max_workers=5) as pool:list(pool.map(batch,[files[k::5] for k in range(5)]))
            print('DOWNLOADED',len(files),flush=True)
    finally:c.close()

if __name__=='__main__':main()
