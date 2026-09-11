"""Read-only bounded inventory and donor serialization probe on the new host."""
import collections,json,io,gzip
from pathlib import Path
import torch
B=Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814')
bank=B/'runtime/objectnav_hm3d_v2/online_candidate_v49_rotation_reset_official600_15way_20260817/wrong_scene_bank_safe.jsonl'
rows=[json.loads(x) for x in bank.read_text().splitlines() if x.strip()]
def sizes(x):
    if torch.is_tensor(x):return x.numel()*x.element_size()
    if isinstance(x,dict):return sum(sizes(v) for v in x.values())
    if isinstance(x,(list,tuple)):return sum(sizes(v) for v in x)
    return 0
samples=[]
for i in [0,100,500,1000,2000,4000,6000,6639]:
    p=Path(rows[i]['training_cache_path']);v=torch.load(p,map_location='cpu',weights_only=False)
    packed=io.BytesIO();torch.save({k:v[k] for k in ('schema','episode_identity_sha256','decision_index','captured_before_policy_decision','goal_coordinates_in_artifact','local_memory')},packed)
    samples.append({'index':i,'path':str(p),'bytes':p.stat().st_size,'keys_tensor_bytes':{k:sizes(x) for k,x in v.items()},
                    'local_memory_keys':list(v['local_memory']),
                    'local_memory_bytes':sizes(v['local_memory']), 'gzip_local_memory_bytes':len(gzip.compress(packed.getvalue(),compresslevel=6))})
out={'donor_rows':len(rows),'samples':samples}
print(json.dumps(out,indent=2))
