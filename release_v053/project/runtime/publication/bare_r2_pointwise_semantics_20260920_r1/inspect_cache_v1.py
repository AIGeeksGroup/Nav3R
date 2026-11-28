"""Read-only: print the structure of one v26-style capture cache (.pt): batch keys/shapes/dtypes, local_memory keys, logits."""
import sys, glob, torch
f = sorted(glob.glob(sys.argv[1]))[0]; d = torch.load(f, map_location='cpu', weights_only=False)
print('file', f.split('/')[-1]); print('top keys', list(d.keys()))
b = d['batch']
for k, v in b.items():
    if torch.is_tensor(v): print(f'  batch[{k}] {tuple(v.shape)} {v.dtype}')
    else: print(f'  batch[{k}] {type(v).__name__} {str(v)[:80]}')
lm = d.get('local_memory')
if isinstance(lm, dict):
    for k, v in lm.items(): print(f'  local_memory[{k}]', tuple(v.shape) if torch.is_tensor(v) else type(v).__name__, (v.dtype if torch.is_tensor(v) else ''))
else: print('local_memory type', type(lm).__name__)
for k in ('baseline_ground_logits', 'baseline_decision_logits', 'goal_category', 'runtime'):
    if k in d: v = d[k]; print(' ', k, tuple(v.shape) if torch.is_tensor(v) else str(v)[:200])
