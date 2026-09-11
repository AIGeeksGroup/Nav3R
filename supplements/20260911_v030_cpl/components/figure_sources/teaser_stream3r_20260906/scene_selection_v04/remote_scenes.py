"""Pinned SSH and read-only-root GPU jobs for scene selection."""
from pathlib import Path
import argparse,importlib.util,json
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('pinned',HERE.parents[1]/'figure_candidates/v025_reconstruction_full_outputs_003/remote_job.py')
ssh=importlib.util.module_from_spec(spec);spec.loader.exec_module(ssh)
REMOTE=ssh.ROOT+'/runtime/publication/teaser_scene_selection_20260906_004'
def main():
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['preview','render','scan','scan2','camera_probe','probe_summary','infer','candidate_preview','probe','probe_fetch','status','fetch','contacts','pose_metadata']);ap.add_argument('--scene');a=ap.parse_args()
    assert a.scene is None or a.scene in ['6s7QHgap2fW','cvZr5TUy5C5','p53SfW6mjZe','wcojb4TFT35','cvZr5TUy5C5_scan','cvZr5TUy5C5_scan2']
    c=ssh.connect()
    try:
        if a.action in ['preview','render','probe','infer','scan','scan2','camera_probe']:
            ssh.run(c,f"""
from pathlib import Path
import subprocess
p=Path({REMOTE!r});gpu=subprocess.check_output(['nvidia-smi','-i','7','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits']).decode().strip().split(',')
assert int(gpu[0])<1000 and int(gpu[1])<5,('GPU 7 busy',gpu)
if {a.action=='preview'!r}:
 assert p.parent==Path({ssh.ROOT+'/runtime/publication'!r}) and p.name=='teaser_scene_selection_20260906_004'
 p.mkdir(mode=0o700,exist_ok=False)
 for n in ['tmp','cache']:(p/n).mkdir()
""")
            if a.action=='preview':
                s=c.open_sftp()
                try:
                    with s.file(REMOTE+'/scene_job.py','wx') as f:f.write((HERE/'scene_job.py').read_bytes())
                finally:s.close()
            if a.action=='probe':
                s=c.open_sftp()
                try:
                    with s.file(REMOTE+'/render_probe.py','wx') as f:f.write((HERE/'render_probe.py').read_bytes())
                finally:s.close()
            if a.action in ['scan','scan2']:
                s=c.open_sftp()
                try:
                    scan_file='render_office_scan.py' if a.action=='scan' else 'render_office_scan_v2.py'
                    with s.file(REMOTE+'/'+scan_file,'wx') as f:f.write((HERE/scan_file).read_bytes())
                finally:s.close()
            if a.action=='camera_probe':
                s=c.open_sftp()
                try:
                    with s.file(REMOTE+'/camera_consistency_probe.py','wx') as f:f.write((HERE/'camera_consistency_probe.py').read_bytes())
                finally:s.close()
            if a.action=='render':
                s=c.open_sftp()
                try:
                    filename='scene_job_verified_'+a.scene+'.py'
                    with s.file(REMOTE+'/'+filename,'wx') as f:f.write((HERE/'scene_job.py').read_bytes())
                finally:s.close()
            if a.action=='infer':
                s=c.open_sftp()
                try:
                    with s.file(REMOTE+'/infer_candidate_'+a.scene+'.py','wx') as f:f.write((HERE/'infer_candidate.py').read_bytes())
                finally:s.close()
            stage=a.action+('_'+a.scene if a.scene else '')
            args=[a.action]+(['--scene',a.scene] if a.scene else [])
            filename='scene_job.py'
            if a.action=='probe':args=[];filename='render_probe.py'
            if a.action=='render':filename='scene_job_verified_'+a.scene+'.py'
            if a.action=='infer':filename='infer_candidate_'+a.scene+'.py';args=['--scene',a.scene]
            if a.action=='scan':filename='render_office_scan.py';args=[]
            if a.action=='scan2':filename='render_office_scan_v2.py';args=[]
            if a.action=='camera_probe':filename='camera_consistency_probe.py';args=[]
            py=ssh.ROOT+'/runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python'
            if a.action=='infer':py=ssh.PYTHON
            ssh.run(c,f"""
from pathlib import Path
import subprocess,os,json
p=Path({REMOTE!r});env=dict(os.environ)
env.update({{'PYTHONDONTWRITEBYTECODE':'1','CUDA_VISIBLE_DEVICES':'7','CUDA_DEVICE_ORDER':'PCI_BUS_ID',
 'XDG_CACHE_HOME':str(p/'cache'),'TORCH_HOME':str(p/'cache/torch'),'HF_HOME':str(p/'cache/hf'),
 'CUDA_CACHE_PATH':str(p/'cache/cuda'),'TRITON_CACHE_DIR':str(p/'cache/triton'),'TMPDIR':str(p/'tmp'),
 'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','PYTHONUNBUFFERED':'1',
 'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','HABITAT_SIM_LOG':'quiet','MAGNUM_LOG':'quiet'}})
cmd=['/usr/bin/bwrap','--unshare-net','--ro-bind','/','/','--bind',str(p),str(p),'--dev-bind','/dev','/dev','--proc','/proc',
 '--chdir',{ssh.ROOT+'/code'!r},'--',{py!r},'-B',str(p/{filename!r})]+{args!r}
with open(p/{stage+'.log'!r},'xb') as log:
 proc=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True,close_fds=True)
info={{'pid':proc.pid,'command':cmd,'only_writable_host_directory':str(p)}}
with open(p/{stage+'_launch.json'!r},'x') as f:json.dump(info,f,indent=2)
print(json.dumps(info))
""")
        elif a.action=='probe_summary':
            ssh.run(c,f"import json\nfrom pathlib import Path\np=Path({REMOTE!r})\nrows=json.loads((p/'camera_probe/report.json').read_text())\nprint(json.dumps([{{k:r[k] for k in ['i','method','valid','black','rgb_difference']}} for r in rows],indent=2))\n")
        elif a.action=='candidate_preview':
            assert a.scene
            s=c.open_sftp();out=HERE/'candidate_previews'/a.scene;out.mkdir(parents=True,exist_ok=True)
            try:
                for n in ['input_contact.png','observations.json','camera_poses.npz','reconstruction_angles.png','manifest.json','completion.json']:
                    if not (out/n).exists():s.get(REMOTE+'/candidates/'+a.scene+'/'+n,str(out/n))
            finally:s.close()
        elif a.action=='probe_fetch':
            s=c.open_sftp();out=HERE/'probe';out.mkdir(exist_ok=True)
            try:
                for n in ['repeated_pose_contact.png','report.json']:
                    if not (out/n).exists():s.get(REMOTE+'/probe/'+n,str(out/n))
            finally:s.close()
        elif a.action=='pose_metadata':
            result=ssh.run(c,f"""
from pathlib import Path
import json
p=Path({ssh.ROOT!r})/'runtime/ptv3/reconstructed_hm3d_multiwindow_131072_canonicalref_5val/scans_train'
for scene in sorted(p.iterdir()):
 print('SCENE',scene.name)
 for n in ['known_camera_calibration.json','fixed_reference.json','sim3_alignment.json']:
  if (scene/n).exists():print(n,(scene/n).read_text())
""")
            (HERE/'pose_metadata.txt').write_text(result,encoding='utf8')
        elif a.action=='contacts':
            s=c.open_sftp()
            try:
                for sid in ['6s7QHgap2fW','cvZr5TUy5C5','p53SfW6mjZe','wcojb4TFT35']:
                    out=HERE/'contacts'/sid;out.mkdir(parents=True,exist_ok=True)
                    for n in ['input_contact.png','observations.json','camera_poses.npz']:
                        if not (out/n).exists():s.get(REMOTE+'/previews/'+sid+'/'+n,str(out/n))
                    print('CONTACT',sid,flush=True)
            finally:s.close()
        elif a.action=='status':
            ssh.run(c,f"from pathlib import Path\np=Path({REMOTE!r})\nfor f in sorted(p.glob('*.json')):\n if not f.name.endswith('_launch.json'):print(f.name,f.read_text()[-1200:])\nfor f in sorted(p.glob('*.log')):\n if f.name.startswith(('infer','scan','camera')):print(f.name,f.read_text(errors='replace')[-1000:])\n")
        else:
            s=c.open_sftp();out=HERE/'data';out.mkdir(exist_ok=True)
            try:
                files=[]
                def walk(remote,relative=''):
                    import stat
                    if relative.count('/')==2 and relative.startswith(('previews/','candidates/')):
                        try:s.stat(remote+'/observations.json')
                        except FileNotFoundError:return
                    for entry in s.listdir_attr(remote):
                        rel=relative+entry.filename
                        if stat.S_ISDIR(entry.st_mode):
                            if entry.filename not in ['cache','tmp']:walk(remote+'/'+entry.filename,rel+'/')
                        elif entry.filename.endswith(('.png','.json','.npz')):files.append(rel)
                walk(REMOTE)
                if a.scene:files=[rel for rel in files if rel.startswith('candidates/'+a.scene+'/')]
                from concurrent.futures import ThreadPoolExecutor
                remaining=[rel for rel in files if not (out/rel).exists()]
                def batch(names):
                    channel=c.open_sftp()
                    try:
                        for rel in names:
                            target=out/rel;target.parent.mkdir(parents=True,exist_ok=True)
                            channel.get(REMOTE+'/'+rel,str(target))
                    finally:channel.close()
                with ThreadPoolExecutor(max_workers=5) as pool:list(pool.map(batch,[remaining[k::5] for k in range(5)]))
                print('FETCHED',len(files))
            finally:s.close()
    finally:c.close()
if __name__=='__main__':main()
