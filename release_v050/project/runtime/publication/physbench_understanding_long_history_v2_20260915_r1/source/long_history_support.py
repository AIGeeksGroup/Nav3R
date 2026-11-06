"""Protocol-only utilities; no ground truth or policy changes."""
import hashlib
import json
import os
from pathlib import Path

SLOTS = [(12,50),(50,100),(100,150),(150,200),(200,250),(250,300),(300,350),(350,400),(400,450),(450,500)]

def slot_for(action_count):
    return next((i for i,(lo,hi) in enumerate(SLOTS) if lo <= action_count < hi), None)

def stage_for(action_count):
    return 'early' if action_count < 100 else 'middle' if action_count < 200 else 'late'

def select_rows(rows):
    """All decision scores retained for audit; first actual decision per slot scored."""
    seen=set(); output=[]
    for row in rows:
        key=(row['pair']['episode_identity_sha256'],row['long_history']['slot'])
        if key[1] is not None and key not in seen:
            seen.add(key);output.append(row)
    return output

def write_row(*,out,selected,decision_index,details,action_count,actions,pose):
    from paired_support import write_evaluation_row
    meta=dict(schema='long-history-natural-decision/v2',action_count=int(action_count),
        slot=slot_for(action_count),stage=stage_for(action_count),
        observation_pose_sha256=hashlib.sha256(pose.tobytes()).hexdigest(),
        additional_policy_decisions=0,additional_actions=0,uses_future_observations=False,
        cumulative_translation_m=sum(float(a.get('displacement_m',0)) for a in actions if a['action']=='MOVE_FORWARD'),
        initial_scan_actions=sum(a['phase']=='initial_scan' for a in actions),
        budget=int(os.environ['OBJECTNAV_V26_MAX_STEPS']),
        scope=os.environ['NAV3R_LONG_HISTORY_RUN_KIND'])
    write_evaluation_row(out=out,selected=selected,decision_index=decision_index,
        details=details,teacher=None,distances=None,endpoint=meta)

def point_summary(local_memory,batch):
    import torch
    if local_memory is None:return dict(fusion_active=False,local_coverage=None)
    mask=local_memory['local_point_mask'].bool()
    count=mask.sum(-1)
    real=batch['real_obj_pad_masks'].bool() & batch['query_pad_masks'].bool()
    result=dict(fusion_active=True,local_tokens_per_candidate=count.detach().cpu().reshape(-1).tolist(),
        local_coverage=float((count[real]>=8).float().mean()) if real.any() else None,
        mask_sha256=hashlib.sha256(mask.detach().cpu().numpy().tobytes()).hexdigest())
    for k in ['local_confidence','local_age','local_observation_count','local_shell_counts','reconstruction_quality']:
        v=local_memory.get(k)
        if torch.is_tensor(v):
            x=v.detach().float();result[k]=dict(shape=list(x.shape),mean=float(x.mean()) if x.numel() else None)
    return result
