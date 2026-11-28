"""Bounded same-input architecture audit, restores RNG and never chooses actions."""
import hashlib
import json
import os
import random
from pathlib import Path
import numpy as np
import torch

_done=False

def clone(v):
    if torch.is_tensor(v):return v.clone()
    if isinstance(v,dict):return {k:clone(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return type(v)(clone(x) for x in v)
    return v

def fingerprint(v):
    h=hashlib.sha256()
    def add(x):
        if torch.is_tensor(x):
            y=x.detach().cpu().contiguous();h.update(str((tuple(y.shape),str(y.dtype))).encode());h.update(y.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(x,dict):
            for k in sorted(x):h.update(str(k).encode());add(x[k])
        elif isinstance(x,(tuple,list)):
            for z in x:add(z)
        elif isinstance(x,np.ndarray):h.update(x.tobytes())
        else:h.update(repr(x).encode())
    add(v);return h.hexdigest()

def capture_rng():
    return (random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all())

def restore_rng(s):
    random.setstate(s[0]);np.random.set_state(s[1]);torch.set_rng_state(s[2]);torch.cuda.set_rng_state_all(s[3])

def run_once(*,system,batch,point_cache,local_memory,baseline,local_output,control_fn):
    global _done
    if _done:return
    rng=capture_rng()
    before=fingerprint(dict(batch=batch,point_cache=point_cache,local_memory=local_memory))
    weights_before=fingerprint(system.state_dict())
    flags_before=[(n,m.training) for n,m in system.named_modules()]
    checks={}
    try:
        with torch.no_grad():
            restore_rng(rng)
            original=system.forward_public_from_point_cache(clone(batch),clone(point_cache),baseline_output=clone(baseline))
            restore_rng(rng)
            replay=system.forward_public_from_local_memory(clone(batch),clone(local_memory),baseline_output=clone(baseline))
            checks['original_vs_cached_logits_exact']=all(torch.equal(original[k],replay[k]) for k in ['ground_logits','decision_logits'])
            checks['cached_vs_live_logits_exact']=all(torch.equal(replay[k],local_output[k]) for k in ['ground_logits','decision_logits'])
            restore_rng(rng)
            zero=system.forward_public_from_local_memory(clone(batch),control_fn(clone(local_memory),'ptv3_backbone_zero'),baseline_output=clone(baseline))
            for key,delta,cal in [('ground_logits','mtu3d_task_ground_delta',system.logit_calibrator.ground),('decision_logits','mtu3d_task_decision_delta',system.logit_calibrator.decision)]:
                actual=zero[key]+baseline[delta] if delta in baseline else zero[key]
                checks['ptv3_zero_'+key+'_exact_baseline']=torch.equal(actual,cal(baseline[key]))
        checks['inputs_unmodified']=fingerprint(dict(batch=batch,point_cache=point_cache,local_memory=local_memory))==before
        checks['model_state_unmodified']=fingerprint(system.state_dict())==weights_before
        checks['training_flags_unmodified']=flags_before==[(n,m.training) for n,m in system.named_modules()]
    finally:
        restore_rng(rng)
    checks['rng_restored_exact']=fingerprint(capture_rng())==fingerprint(rng)
    dest=Path(os.environ['NAV3R_UNDERSTANDING_OUTPUT'])/'interface_audit.json'
    result=dict(passed=all(checks.values()),checks=checks,performance_not_used_for_gate=True)
    with dest.open('x') as f:json.dump(result,f,indent=2)
    assert result['passed'],result
    _done=True
