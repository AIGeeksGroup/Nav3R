"""Read-only inventory of existing navigation scene archives."""
from pathlib import Path
import importlib.util
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('pinned',HERE.parents[1]/'figure_candidates/v025_reconstruction_full_outputs_003/remote_job.py')
ssh=importlib.util.module_from_spec(spec);spec.loader.exec_module(ssh)
c=ssh.connect()
try:
    result=ssh.run(c,f'''
from pathlib import Path
import json,subprocess
root=Path({ssh.ROOT!r})
pt=root/'runtime/ptv3'
print('GPUS',subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits']).decode())
print('ARCHIVE_DIRS',[p.name for p in pt.iterdir() if p.is_dir() and ('reconstruct' in p.name or 'hm3d' in p.name)])
p=pt/'reconstructed_hm3d_multiwindow_131072_canonicalref_5val/scans_train'
for scene in sorted(p.iterdir()):
 if scene.is_dir():
  meta=json.loads((scene/'provenance.json').read_text()) if (scene/'provenance.json').exists() else {{}}
  print('SCENE',scene.name,json.dumps({{'files':[(x.name,x.stat().st_size) for x in scene.iterdir() if x.is_file()],
   'meta':{{k:v for k,v in meta.items() if k!='selected_frame_names'}},
   'selected_frames':len(meta.get('selected_frame_names',[])), 'unique_frames':len(set(meta.get('selected_frame_names',[])))}}))
print('VAL_MESH_DIRS',[p.name for p in (root/'runtime/habitat/data/scene_datasets/hm3d/val').iterdir() if p.is_dir()])
''')
    (HERE/'inventory.txt').write_text(result,encoding='utf8')
finally:c.close()
