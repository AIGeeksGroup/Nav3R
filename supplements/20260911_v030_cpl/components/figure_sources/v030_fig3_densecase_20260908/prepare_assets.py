"""Render measured replay geometry without filling holes or synthesizing pixels."""
from pathlib import Path
import json, hashlib
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
ASSETS=HERE/'assets'; ASSETS.mkdir(exist_ok=True)
choice=next(r for r in json.loads((HERE/'shortlist.json').read_text()) if r['shortlist_index']==12)
SRC=HERE/'source'/choice['case']
row=json.loads((SRC/'source_record.json').read_text())
audit=json.loads((SRC/'reconstruction_audit.json').read_text())
d=next(x for x in row['decision_trace'] if x['step']==choice['step'])
target=np.asarray(d['details']['candidate_locs_habitat_world_xyz'][choice['candidate']])
assert d['details']['candidate_real_object_mask'][choice['candidate']]
assert np.array_equal(target,np.asarray(choice['candidate_world']))
assert audit['events'][42]['source_acceptance'] is True
assert audit['events'][43]['snapshot']==choice['snapshot']=='clouds/0042.npz'
cloud=np.load(SRC/choice['snapshot']); xyz=cloud['points']; rgb=cloud['colors']
for step in [35,42]:
    obs=np.load(SRC/f'observations/{step:04d}.npz')
    Image.fromarray(obs['rgb']).save(ASSETS/f'rgb_{step}.png')

def render(name,points,colors,center=None,include_rings=False):
    yaw,pitch=45,30
    a,b=np.deg2rad([yaw,pitch])
    right=np.array([np.cos(a),0,-np.sin(a)])
    up=np.array([np.sin(a)*np.sin(b),np.cos(b),np.cos(a)*np.sin(b)])
    basis=np.stack([right,up,np.cross(right,up)],axis=1)
    center=(points.min(0)+points.max(0))/2 if center is None else np.asarray(center)
    q=(points-center)@basis
    width,height=1980,1200
    bounds=q[:,:2]
    if include_rings:
        theta=np.linspace(0,2*np.pi,361)
        rings=np.stack([3*np.cos(theta),np.zeros_like(theta),3*np.sin(theta)],axis=1)@basis
        bounds=np.concatenate([bounds,rings[:,:2]])
    low=bounds.min(0); high=bounds.max(0); mid=(low+high)/2
    span=max(high[0]-low[0],(high[1]-low[1])*width/height)*1.09
    lim=[mid[0]-span/2,mid[0]+span/2,mid[1]-span/2*height/width,mid[1]+span/2*height/width]
    order=np.argsort(q[:,2])
    fig=plt.figure(figsize=(6.6,4),dpi=300,facecolor='white')
    ax=fig.add_axes([0,0,1,1]); ax.set_axis_off(); ax.set_xlim(lim[:2]); ax.set_ylim(lim[2:])
    ax.scatter(q[order,0],q[order,1],s=1.05,c=colors[order]/255,marker='o',linewidths=0,rasterized=True)
    fig.savefig(ASSETS/(name+'.png'),dpi=300,facecolor='white'); plt.close(fig)
    return {'yaw_deg':yaw,'pitch_deg':pitch,'basis':basis.tolist(),'center':center.tolist(),
            'limits':lim,'width':width,'height':height,'point_count':len(points),'point_size_pt2':1.05}

dist=np.linalg.norm(xyz-target,axis=1); keep=dist<=3
counts=[int((dist<=r).sum()) for r in [.5,1.5,3]]
assert counts==choice['raw_cumulative_counts']
manifest={
    'case':{'scene':choice['scene'],'episode':choice['episode'],'goal':choice['goal'],'identity':choice['identity']},
    'selection':{'archives_screened':6,'decision_states_screened':49,'object_candidate_state_pairs_screened':3078,
                 'shortlisted_pairs_visually_compared':22,'finalist_views_compared':48,'chosen_shortlist_index':12,
                 'additional_same_candidate_decision_states_compared':6,'additional_step_views_compared':24,
                 'scope':'Six available audited qualitative success replays; not the entire evaluation set.',
                 'rationale':'Recognizable sofa, windows, coffee table and floor; strongest geometric support score; central candidate with more balanced visible neighborhood coverage than candidate 30 at step 97; cleaner room coverage than earlier or later states.'},
    'source_directory':str(SRC.relative_to(HERE)),
    'point_source':'Audited post-hoc replay of the recorded ObjectNav actions; original reconstruction and admission code.',
    'map_step':42,'decision_step':43,'rgb_steps':[35,42],
    'candidate_index':24,'candidate_world':target.tolist(),'candidate_is_real_object':True,
    'candidate_is_selected_action':False,'actual_selected_action_candidate':d['details']['selected_object_index'],
    'shells':{'radii_m':[.5,1.5,3.0],'capacities':[32,20,12],
              'visualization':'Horizontal cross-sections of spherical 3D support. Not attention weights or an exact saved PTv3 token sample.'},
    'arbitration':d['details']['v183_active_class_safe_audit'],
    'raw_cumulative_counts':counts,'previous_candidate_raw_cumulative_counts':[59,3633,27628],
    'local_geometric_counts':[counts[0],counts[1]-counts[0],counts[2]-counts[1]],
}
manifest['global']=render('accepted_map',xyz,rgb)
manifest['local']=render('local_geometry',xyz[keep],rgb[keep],center=target,include_rings=True)
manifest['source_files']={str(p.relative_to(HERE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in SRC.rglob('*') if p.is_file()}
manifest['asset_hashes']={name:hashlib.sha256((ASSETS/name).read_bytes()).hexdigest() for name in ['rgb_35.png','rgb_42.png','accepted_map.png','local_geometry.png']}
(HERE/'provenance.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print(json.dumps({'case':manifest['case'],'map_points':len(xyz),'raw_cumulative_counts':counts,
                  'candidate_is_selected_action':False,'selected_action_candidate':manifest['actual_selected_action_candidate']}))
