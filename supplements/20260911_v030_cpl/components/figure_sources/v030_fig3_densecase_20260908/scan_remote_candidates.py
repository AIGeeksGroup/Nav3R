"""Read-only geometric ranking of every recorded decision/candidate in six audited replays.

This script is sent on stdin to the existing reconstruction Python environment.
No navigation inference, file writes, or metric changes occur on the remote host.
CASES is injected by the local launcher from the known showcase manifest.
"""
from pathlib import Path
import json, math, hashlib
import numpy as np
from scipy.spatial import cKDTree

ranked=[]; summary=[]
for case in CASES:
    root=Path(case['media']['source_replay_directory'])
    row=json.loads((root/'source_record.json').read_text())
    audit=json.loads((root/'reconstruction_audit.json').read_text())
    cons=json.loads((root/'three_video_consistency_audit.json').read_text())
    assert cons['available_evidence_consistency_passed']
    assert hashlib.sha256((root/'three_video_consistency_audit.json').read_bytes()).hexdigest()==case['media']['source_audit_sha256']
    assert row['identity_sha256']==case['selection']['identity_sha256']
    bystep={e['step']:e for e in audit['events']}
    total=0; validsteps=0
    for di,d in enumerate(row['decision_trace']):
        step=d['step'];event=bystep[step];snapshot=event['snapshot']
        if snapshot is None:continue
        points=np.load(root/snapshot)['points'].astype(np.float64)
        if len(points)<128:continue
        xyz=np.asarray(d['details']['candidate_locs_habitat_world_xyz'],dtype=float)
        mask=np.asarray(d['details']['candidate_real_object_mask'],dtype=bool)
        assert len(mask)==len(xyz)
        indices=np.where(mask & np.isfinite(xyz).all(1))[0]
        if not len(indices):continue
        raw=cKDTree(points)
        # 5cm occupied voxels are used only for viewpoint-independent display selection.
        # These are not the policy's PTv3 tokens or feature cache.
        _,vi=np.unique(np.floor(points/.05).astype(np.int32),axis=0,return_index=True)
        vox=points[vi];tree=cKDTree(vox)
        rawn=np.stack([raw.query_ball_point(xyz[indices],r,return_length=True) for r in [.5,1.5,3]],axis=1)
        voxn=np.stack([tree.query_ball_point(xyz[indices],r,return_length=True) for r in [.5,1.5,3]],axis=1)
        nearest=raw.query(xyz[indices],k=1)[0]
        selected=d['details']['selected_object_index']
        arb=d['details'].get('v183_active_class_safe_audit') or {}
        for j,idx in enumerate(indices):
            local=vox[tree.query_ball_point(xyz[idx],.5)]-xyz[idx]
            octants=len(np.unique((local>=0).astype(int)@[1,2,4])) if len(local) else 0
            spread=float(np.linalg.norm(np.std(local,axis=0))) if len(local)>1 else 0.
            score=2*math.log1p(int(voxn[j,0]))+math.log1p(int(voxn[j,1]))+.25*math.log1p(int(voxn[j,2]))+.10*octants+.5*min(spread/.35,1)
            ranked.append({'case':case['folder'],'scene':row['scene_id'],'episode':row['episode_id'],'goal':row['object_category'],
                'identity':row['identity_sha256'],'step':step,'decision_index':di,'candidate':int(idx),
                'candidate_world':xyz[idx].tolist(),'snapshot':snapshot,'map_points':len(points),
                'raw_cumulative_counts':rawn[j].astype(int).tolist(),'occupied_5cm_cumulative_counts':voxn[j].astype(int).tolist(),
                'near_octants':octants,'near_spread_m':spread,'nearest_point_m':float(nearest[j]),
                'selected_action_candidate':bool(idx==selected),'point_branch_accepted':bool(arb.get('accept_point_branch',False)),
                'score':score})
        total+=len(indices);validsteps+=1
    summary.append({'case':case['folder'],'scene':row['scene_id'],'decisions':len(row['decision_trace']),'eligible_decisions':validsteps,'object_candidate_states':total})
print(json.dumps({'selection_scope':'All available audited fixed-action replay archives in six scenes; all their recorded decisions and real object candidates. Visual selection only, not quantitative evaluation.',
                  'score_definition':'2log(1+v0.5)+log(1+v1.5)+0.25log(1+v3)+0.1 occupied near octants+0.5 clipped spatial spread. v denotes occupied 5cm display-selection voxels. No navigation outcomes or logit gains in the score.',
                  'scenes':summary,'ranked':sorted(ranked,key=lambda r:-r['score'])}))
