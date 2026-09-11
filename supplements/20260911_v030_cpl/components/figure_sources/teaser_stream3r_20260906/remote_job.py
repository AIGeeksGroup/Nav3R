"""Only this brand-new remote directory is writable; all original paths are read-only."""
from pathlib import Path
import argparse, importlib.util, json

LOCAL=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('pinned_ssh',LOCAL.parent/'figure_candidates/v025_reconstruction_full_outputs_003/remote_job.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
ORIGINAL=base.ROOT+'/runtime/publication/teaser_stream3r_20260906_001'
REMOTE=base.ROOT+'/runtime/publication/teaser_stream3r_20260906_002'

def main():
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['render','infer','status','preview','download']);a=ap.parse_args()
    c=base.connect()
    try:
        if a.action in ['render','infer']:
            if a.action=='infer':
                base.run(c,f"from pathlib import Path\np=Path({REMOTE!r})\np.mkdir(mode=0o700,exist_ok=False)\nfor n in ['cache','tmp']: (p/n).mkdir()\nfor n in ['observations','camera_poses.npz','observations.json','source_before.json','input_contact.png']: (p/n).symlink_to(Path({ORIGINAL!r})/n)\n")
                s=c.open_sftp()
                code=Path('D:/Desktop/Nav3R/publication/objectnav_v187_v189_v191_cpl_20260901/code')
                items=[('remote_assets.py',LOCAL/'remote_assets.py'),('worker_snapshot.py',code/'scripts/mtu3d_objectnav_worker.py'),
                       ('zplusm_geometry_snapshot.py',code/'nav3r/navigation/zplusm_geometry.py'),('stream_session_snapshot.py',code/'nav3r/stream_session.py')]
                for n,p in items:
                    with s.file(REMOTE+'/'+n,'wx') as f:f.write(p.read_bytes())
                s.close()
            if a.action=='render':
                base.run(c,f"from pathlib import Path\np=Path({REMOTE!r})\np.mkdir(mode=0o700,exist_ok=False)\nfor n in ['cache','tmp']: (p/n).mkdir()\n")
                s=c.open_sftp()
                with s.file(REMOTE+'/remote_assets.py','wx') as f:f.write((LOCAL/'remote_assets.py').read_bytes())
                s.close()
            envname='physbench-objectnav-habitat39' if a.action=='render' else 'physbench-nav3r-reconstruction'
            py=base.ROOT+'/runtime/physbench_envs/envs/'+envname+'/bin/python'
            base.run(c,f"""
from pathlib import Path
import os,subprocess,json
p=Path({REMOTE!r})
env=dict(os.environ)
env.update({{'PYTHONDONTWRITEBYTECODE':'1','CUDA_VISIBLE_DEVICES':'7','CUDA_DEVICE_ORDER':'PCI_BUS_ID',
 'XDG_CACHE_HOME':str(p/'cache'),'TORCH_HOME':str(p/'cache/torch'),'HF_HOME':str(p/'cache/hf'),
 'CUDA_CACHE_PATH':str(p/'cache/cuda'),'TRITON_CACHE_DIR':str(p/'cache/triton'),
 'MPLCONFIGDIR':str(p/'cache/mpl'),'NUMBA_CACHE_DIR':str(p/'cache/numba'),'TMPDIR':str(p/'tmp'),
 'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','PYTHONUNBUFFERED':'1',
 'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','HABITAT_SIM_LOG':'quiet','MAGNUM_LOG':'quiet'}})
cmd=['/usr/bin/bwrap','--unshare-net','--ro-bind','/','/','--bind',str(p),str(p),
     '--dev-bind','/dev','/dev','--proc','/proc','--chdir',{base.ROOT+'/code'!r},'--',{py!r},'-B',str(p/'remote_assets.py'),{a.action!r}]
with open(p/{a.action+'.log'!r},'xb') as log:
 proc=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True,close_fds=True)
info={{'pid':proc.pid,'command':cmd,'only_writable_host_directory':str(p)}}
with open(p/{a.action+'_launch.json'!r},'x') as f:json.dump(info,f,indent=2)
print(json.dumps(info))
""")
        elif a.action=='status':
            base.run(c,f"from pathlib import Path\np=Path({REMOTE!r})\nfor n in ['render.log','infer.log','render_failure.json','infer_failure.json','completion.json']:\n f=p/n\n if f.exists():print(n,f.read_text(errors='replace')[-4500:])\n")
        else:
            s=c.open_sftp();out=LOCAL/'data';out.mkdir(exist_ok=True)
            try:
                files=['input_contact.png','observations.json','camera_poses.npz']
                if a.action=='download':
                    files+=['inference.json','completion.json','source_before.json','source_after.json','source_snapshots.json']
                    for d in ['observations','predictions']:
                        (out/d).mkdir(exist_ok=True)
                        files += [d+'/'+x.filename for x in s.listdir_attr(REMOTE+'/'+d) if x.filename.endswith('.npz') or x.filename.endswith('.png')]
                from concurrent.futures import ThreadPoolExecutor
                remaining=[n for n in files if not (out/n).exists()]
                def batch(names):
                    channel=c.open_sftp()
                    try:
                        for name in names:channel.get(REMOTE+'/'+name,str(out/name))
                    finally:channel.close()
                with ThreadPoolExecutor(max_workers=5) as pool:
                    list(pool.map(batch,[remaining[k::5] for k in range(5)]))
                print('DOWNLOADED',len(files),'files')
            finally:s.close()
    finally:c.close()

if __name__=='__main__':main()
