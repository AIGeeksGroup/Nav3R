"""Compare available original telemetry with post-hoc replay without editing either."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np


def main(a):
    sys.path.insert(0,str(a.code))
    from nav3r.navigation.mtu3d_objectnav import depth_clearance
    row=json.loads((a.output/'source_record.json').read_text())
    cap=json.loads((a.output/'capture_audit.json').read_text())
    recpath=a.output/'reconstruction_audit.json'
    rec=json.loads(recpath.read_text()) if recpath.exists() else None
    clearance=[];pos=[]
    for i,act in enumerate(row['action_trace']):
        with np.load(a.output/'observations'/f'{i:04d}.npz') as d:
            pos.append(d['position'])
            if isinstance(act.get('clearance_m'),dict):
                got=depth_clearance(d['depth'])
                clearance.append({'step':i,'maximum_error_m':max(abs(got[k]-v) for k,v in act['clearance_m'].items())})
    dtgs=[x['dtg_abs_error_m'] for x in cap['per_step'] if x.get('dtg_abs_error_m') is not None]
    result={'identity_sha256':row['identity_sha256'],'scene_id':row['scene_id'],'steps':len(pos),
        'capture_audit_passed':cap['trajectory_audit_passed'],
        'per_step_dtg_max_error_m':max(dtgs) if dtgs else None,
        'depth_clearance_rows':len(clearance),'depth_clearance_max_error_m':max(x['maximum_error_m'] for x in clearance),
        'depth_clearance_mismatch_steps':[x for x in clearance if x['maximum_error_m']>1e-5],
        'vertical_span_m':float(np.ptp(np.asarray(pos)[:,1])),
        'historical_raw_rgbd_and_cloud_hashes_available':False,
        'claim_limit':'Trajectory, encoded RGB, recorded depth statistics and reconstruction telemetry can be verified; historical per-pixel depth or cloud bitwise identity cannot be proved without original hashes.'}
    if rec:
        keys=['zplusm_update_accepted','zplusm_update_skipped','zplusm_update_skipped_reason',
            'cumulative_points','ptv3_trusted_voxels','stream_session_reset_before_update',
            'point_map_commit_requested','zplusm_stream_state_advance_accepted',
            'reconstruction_input_source','zplusm_input_views','decision_history_views_available']
        compared=0;diff=[];count_comparable=0;count_matches=0
        for ev in rec['events']:
            i=ev['step'];act=row['action_trace'][i]
            original=(act.get('scan_update') or act.get('navigation_point_update') or {}).get('zplusm_runtime')
            if original is None:
                continue
            got=ev['runtime'] or {}
            if 'cumulative_points' in original:
                count_comparable+=1;count_matches+=int(ev['points']==original['cumulative_points'])
            for k in keys:
                if k in original:
                    compared+=1
                    if got.get(k)!=original[k]:
                        diff.append({'step':i,'key':k,'original':original[k],'replay':got.get(k)})
        result.update(reconstruction_seconds=rec['reconstruction_seconds'],
            reconstruction_acceptance_matches=rec['acceptance_matches'],
            reconstruction_frames=rec['frames'],final_points=rec['final_points'],
            point_count_comparable_steps=count_comparable,point_count_matching_steps=count_matches,
            reconstruction_telemetry_fields_compared=compared,reconstruction_telemetry_mismatches=diff)
        result['available_evidence_consistency_passed']=bool(cap['trajectory_audit_passed'] and not diff
            and not result['depth_clearance_mismatch_steps'] and max(dtgs,default=0)<1e-4)
    (a.output/'three_video_consistency_audit.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if not k.endswith('mismatches') and not k.endswith('mismatch_steps')}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--code',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    main(p.parse_args())
