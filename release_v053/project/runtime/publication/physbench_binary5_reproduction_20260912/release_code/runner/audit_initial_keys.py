import json
from pathlib import Path
import run_historical_binary as setup
import torch
from safetensors import safe_open
from stream3r.models.stream3r import STream3R

model=STream3R(in_chans=5,freeze='backbone',hint_adapter_init_scale=0.0)
state=set(model.state_dict())
with safe_open(setup.BASE/'downloads/model/nav3r/model_mvsplat_prior.safetensors',framework='pt',device='cpu') as f:
    keys=set(f.keys())
    rows={prefix:{'matched':len({prefix+k for k in state}&keys),
                  'missing':sorted({prefix+k for k in state}-keys),
                  'extra':sorted(keys-{prefix+k for k in state})}
          for prefix in ['net.','','model.','module.net.']}
    best=max(rows,key=lambda p:rows[p]['matched'])
    result={'network_tensor_count':len(state),'file_tensor_count':len(keys),'best_prefix':best,**rows[best]}
(setup.BASE/'initial_weight_key_audit.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
