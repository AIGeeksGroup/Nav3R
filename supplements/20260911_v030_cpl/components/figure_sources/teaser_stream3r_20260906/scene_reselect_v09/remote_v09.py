"""Pinned SSH; only newly created isolated run is writable for scene selection."""
from pathlib import Path
import argparse,importlib.util,json,stat
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('pinned',HERE.parents[1]/'figure_candidates/v025_reconstruction_full_outputs_003/remote_job.py')
ssh=importlib.util.module_from_spec(spec);spec.loader.exec_module(ssh)
REMOTE=ssh.ROOT+'/runtime/publication/teaser_scene_reselect_20260907_009'

def main():
 ap=argparse.ArgumentParser();ap.add_argument('action',choices=['inspect','launch','status','fetch','bundle']);ap.add_argument('--script');ap.add_argument('--stage');ap.add_argument('--model',action='store_true');ap.add_argument('--args',nargs='*',default=[]);ap.add_argument('--init',action='store_true');ap.add_argument('--prefix',default='');a=ap.parse_args()
 c=ssh.connect()
 try:
  if a.action=='inspect':
   result=ssh.run(c,f'''
from pathlib import Path
import subprocess,json
r=Path({ssh.ROOT!r})
print(subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits']).decode())
for name in ['reconstructed_hm3d_multiwindow_131072_canonicalref_17train','reconstructed_hm3d_geometry_path_16unseen']:
 p=r/'runtime/ptv3'/name
 print(name,[(str(x.relative_to(p)),[y.name for y in x.iterdir()][:8]) for x in p.glob('scans_train/*')])
print('MESH_SPLITS',[x.name for x in (r/'runtime/habitat/data/scene_datasets/hm3d').iterdir()])
''')
   (HERE/'remote_inventory.txt').write_text(result,encoding='utf8')
  elif a.action=='launch':
   assert a.script and a.stage and Path(a.script).name==a.script
   ssh.run(c,f'''
from pathlib import Path
import subprocess
p=Path({REMOTE!r})
gpu=subprocess.check_output(['nvidia-smi','-i','7','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits']).decode().strip().split(',')
assert int(gpu[0])<1000 and int(gpu[1])<5,('GPU 7 busy',gpu)
if {a.init!r}:
 assert p.parent==Path({ssh.ROOT+'/runtime/publication'!r})
 p.mkdir(mode=0o700,exist_ok=False)
 for n in ['tmp','cache']:(p/n).mkdir()
''')
   s=c.open_sftp()
   try:
    with s.file(REMOTE+'/'+a.script,'wx') as f:f.write((HERE/a.script).read_bytes())
   finally:s.close()
   py=ssh.PYTHON if a.model else ssh.ROOT+'/runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python'
   ssh.run(c,f'''
from pathlib import Path
import subprocess,os,json
p=Path({REMOTE!r});env=dict(os.environ)
env.update({{'PYTHONDONTWRITEBYTECODE':'1','CUDA_VISIBLE_DEVICES':'7','CUDA_DEVICE_ORDER':'PCI_BUS_ID',
 'XDG_CACHE_HOME':str(p/'cache'),'TORCH_HOME':str(p/'cache/torch'),'HF_HOME':str(p/'cache/hf'),
 'CUDA_CACHE_PATH':str(p/'cache/cuda'),'TRITON_CACHE_DIR':str(p/'cache/triton'),'TMPDIR':str(p/'tmp'),
 'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','PYTHONUNBUFFERED':'1',
 'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','HABITAT_SIM_LOG':'quiet','MAGNUM_LOG':'quiet'}})
cmd=['/usr/bin/bwrap','--unshare-net','--ro-bind','/','/','--bind',str(p),str(p),'--dev-bind','/dev','/dev','--proc','/proc',
 '--chdir',{ssh.ROOT+'/code'!r},'--',{py!r},'-B',str(p/{a.script!r})]+{a.args!r}
with open(p/{a.stage+'.log'!r},'xb') as log:
 proc=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True,close_fds=True)
info={{'pid':proc.pid,'command':cmd,'only_writable_host_directory':str(p)}}
with open(p/{a.stage+'_launch.json'!r},'x') as f:json.dump(info,f,indent=2)
print(json.dumps(info))
''')
  elif a.action=='status':
   ssh.run(c,f"from pathlib import Path\np=Path({REMOTE!r})\nfor f in sorted(p.glob('*.log')):print(f.name,f.read_text(errors='replace')[-1800:])\nfor f in sorted(p.glob('*complete.json')):print(f.name,f.read_text()[-1200:])\n")
  elif a.action=='bundle':
   assert a.prefix and '..' not in a.prefix and a.stage and '/' not in a.stage
   ssh.run(c,f'''
from pathlib import Path
import tarfile
p=Path({REMOTE!r});src=p/{a.prefix!r};assert src.resolve().is_relative_to(p)
if {a.prefix.startswith('candidates/')!r}:assert (src/'completion.json').is_file() and (src/'inference_source_after.json').is_file()
with tarfile.open(p/{a.stage+'.tar'!r},'x') as tar:
 for f in sorted(src.rglob('*')):
  if f.is_file() and f.suffix in ['.png','.json','.npz']:tar.add(f,arcname=str(f.relative_to(src)))
print('BUNDLE_BYTES',(p/{a.stage+'.tar'!r}).stat().st_size)
''')
   target=HERE/(a.stage+'.tar');assert not target.exists();s=c.open_sftp()
   try:s.get(REMOTE+'/'+a.stage+'.tar',str(target))
   finally:s.close()
   import tarfile
   dest=HERE/'bundles'/a.stage;dest.mkdir(parents=True,exist_ok=False)
   with tarfile.open(target) as tar:
    for m in tar.getmembers():
     assert (dest/m.name).resolve().is_relative_to(dest.resolve()) and m.isfile()
    tar.extractall(dest,filter='data')
   print('UNPACKED',str(dest))
  elif a.action=='fetch':
   s=c.open_sftp();files=[]
   try:
    def walk(remote,relative=''):
     for e in s.listdir_attr(remote):
      rel=relative+e.filename
      if stat.S_ISDIR(e.st_mode):
       if e.filename not in ['cache','tmp']:walk(remote+'/'+e.filename,rel+'/')
      elif e.filename.endswith(('.png','.json','.npz')) and rel.startswith(a.prefix):files.append(rel)
    walk(REMOTE)
   finally:s.close()
   from concurrent.futures import ThreadPoolExecutor
   remaining=[rel for rel in files if not (HERE/'data'/rel).exists()]
   def batch(names):
    ch=c.open_sftp()
    try:
     for rel in names:
      target=HERE/'data'/rel;target.parent.mkdir(parents=True,exist_ok=True)
      assert not target.exists();ch.get(REMOTE+'/'+rel,str(target))
    finally:ch.close()
   with ThreadPoolExecutor(max_workers=5) as pool:list(pool.map(batch,[remaining[k::5] for k in range(5)]))
   print('FETCHED',len(remaining),'of',len(files),flush=True)
 finally:c.close()
if __name__=='__main__':main()
