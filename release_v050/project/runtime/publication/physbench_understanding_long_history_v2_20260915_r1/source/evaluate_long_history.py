"""Independent GT evaluation of frozen paired outputs; never imported by policy.

Candidate support points are joined to original input RGB-D rays, NOT nearest GT
object centers. Official target instance IDs are used only here, after prediction.
"""
import argparse, csv, gzip, hashlib, json, os
from pathlib import Path
import numpy as np
from prepare_and_probe_semantics import R,N,S,make,prepare

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def json_write(path,value):
    temp=path.with_suffix('.tmp'); temp.write_text(json.dumps(value,indent=2,allow_nan=False)); os.replace(temp,path)

def target_ids(scene,category):
    # Use ALL official category instances, never closest_goal_object_id or position.
    content=R/f'objectnav_hm3d_v2/data/datasets/objectnav_hm3d_v2/val/content/{scene}.json.gz'
    data=json.loads(gzip.open(content,'rt').read())
    goals=data['goals_by_category'][f'{scene}.basis.glb_{category}']
    ids={int(g['object_id']) for g in goals}
    assert ids and all(g['object_category']==category for g in goals)
    return ids, {int(g['object_id']):g['object_name'] for g in goals}

def render_pose(sim,pose,position):
    import habitat_sim as h
    import quaternion
    state=h.AgentState(); state.position=np.asarray(position,dtype=np.float32)
    state.rotation=quaternion.from_rotation_matrix(pose[:3,:3])
    for key in ['rgb','depth','semantic']:
        sensor=h.SixDOFPose(); sensor.position=pose[:3,3].astype(np.float32)
        sensor.rotation=state.rotation; state.sensor_states[key]=sensor
    sim.get_agent(0).set_state(state,reset_sensors=False,infer_sensor_states=False)
    return sim.get_sensor_observations()

def point_labels(points,frames):
    """Invert EXACT legacy MTU3D linspace UVD projection, then depth/ray join."""
    world=points[:,[0,2,1]].astype(np.float64)
    assigned=np.full(len(points),-1,dtype=np.int32)
    best=np.full(len(points),np.inf)
    fx=1/np.tan(np.radians(42)/2)
    for frame in frames:
        pose=frame['pose'].astype(np.float64); depth=frame['depth']; height,width=depth.shape
        camera=(world-pose[:3,3])@pose[:3,:3]
        z=-camera[:,2]; safe=np.maximum(z,1e-6)
        u=camera[:,0]*fx/safe; v=camera[:,1]*(fx*width/height)/safe
        col=np.rint((u+1)*(width-1)/2).astype(int)
        row=np.rint((1-v)*(height-1)/2).astype(int)
        inside=(z>0)&(col>=0)&(col<width)&(row>=0)&(row<height)
        ids=np.flatnonzero(inside)
        if not len(ids):continue
        y,x=row[ids],col[ids]; dz=depth[y,x].astype(np.float64)
        # Quantify full camera XYZ match, not just projected silhouette overlap.
        xyz=np.stack(((2*x/(width-1)-1)*dz/fx,(1-2*y/(height-1))*dz/(fx*width/height),-dz),axis=1)
        err=np.linalg.norm(xyz-camera[ids],axis=1)
        good=(err<=.001)&(err<best[ids])&(np.abs(frame['gt_depth'][y,x]-dz)<=.001)
        idx=ids[good]; assigned[idx]=frame['semantic'][y[good],x[good]]; best[idx]=err[good]
    return assigned,best

def input_frames(support,seen):
    if 'all_observed_frame_paths' in support:
        for path in support['all_observed_frame_paths']:
            if Path(path).stem in seen:continue
            with np.load(path) as f:
                yield f['rgb'],f['depth'],f['sensor_pose_c2w'],f['agent_position']
    else:
        with np.load(support['observation_path']) as obs:
            for fields in zip(obs['rgb'],obs['depth'],obs['sensor_pose_c2w'],obs['agent_position']):yield fields

def score_candidates(pair,mask,labels,targets,observed):
    valid=np.array(pair['candidate_valid'],bool); real=np.array(pair['candidate_is_object'],bool)
    assert np.array_equal(np.flatnonzero(real),np.arange(mask.shape[1]))
    positives=[]; candidates=[]
    for j in range(mask.shape[1]):
        values=labels[mask[:,j]]; total=len(values)
        ids,counts=np.unique(values,return_counts=True)
        counts={int(i):int(c) for i,c in zip(ids,counts)}
        unknown=counts.get(-1,0); target_max=max([counts.get(t,0) for t in targets],default=0)
        positive=total>=50 and target_max>total*.5
        possible_unknown=total>=50 and target_max+unknown>total*.5 and not positive
        if positive:positives.append(j)
        candidates.append(dict(index=j,total_support=total,unknown_support=unknown,
            instance_counts=counts,positive=positive,unknown_might_change_target_label=possible_unknown))
    arms={}
    for arm in ['baseline','correct_deployed','correct_raw_v182']:
        scores=np.array([x if x is not None else -np.inf for x in pair[arm]['ground_logits']])
        active=valid&real
        pred=int(np.argmax(np.where(active,scores,-np.inf))) if active.any() else -1
        hit=pred in positives
        possible=pred>=0 and candidates[pred]['unknown_might_change_target_label']
        arms[arm]=dict(predicted_candidate=pred,grounding_correct=bool(hit),
            observed_target_grounding_correct=bool(observed and hit),
            unknown_upper_bound=bool(observed and (hit or possible)))
    return positives,candidates,arms

def evaluate(run):
    config=prepare(); rows_path=run/'rollout/paired_evaluation.jsonl'
    if not rows_path.exists():raise FileNotFoundError(rows_path)
    all_rows=[json.loads(s) for s in rows_path.read_text().splitlines() if s.strip()]
    from long_history_support import select_rows
    rows=select_rows(all_rows)
    assert len({(r['pair']['episode_identity_sha256'],r['pair']['decision_index']) for r in rows}) == len(rows)
    out=run/'semantic_evaluation';out.mkdir(exist_ok=True)
    identity=None; sim=None; frames=[]; frame_keys=set(); targets=None
    results=[]; audits=[]
    for row in rows:
        pair=row['pair']; new_id=pair['episode_identity_sha256']
        dest=out/f'{new_id}_{pair["decision_index"]:04d}.json'
        if new_id!=identity:
            if sim is not None:sim.close()
            identity=new_id; frames=[];frame_keys=set()
            scene=row['scene_id'];targets,names=target_ids(scene,row['object_category'])
            asset=next(S.glob(f'*-{scene}/{scene}.basis.glb'))
            sim=make(asset,config,True)
            objmap={o.semantic_id:o for o in sim.semantic_scene.objects if o is not None}
            assert all(t in objmap and objmap[t].id==names[t] for t in targets),'official object-ID mismatch'
        support=row['support']
        assert sha(support['support_path'])==support['support_sha256']
        assert sha(support['observation_path'])==support['observation_sha256']
        if True:
            for rgb,depth,pose,pos in input_frames(support,frame_keys):
                key=hashlib.sha256(pose.tobytes()+depth.tobytes()).hexdigest()
                if key in frame_keys:continue
                gt=render_pose(sim,pose,pos)
                delta=np.abs(gt['depth']-depth)
                audit=dict(frame_sha256=key,depth_fraction_within_1mm=float((delta<=.001).mean()),
                    depth_max_abs_delta=float(delta.max()),
                    rgb_mean_abs_delta=float(np.abs(gt['rgb'][...,:3].astype(float)-rgb.astype(float)).mean()),
                    semantic_ids_count=len(np.unique(gt['semantic'])))
                if audit['depth_fraction_within_1mm']<.999:
                    json_write(out/'alignment_failure.json',audit);raise ValueError('semantic replay depth mismatch')
                audits.append(audit)
                visible=max(int(np.count_nonzero(gt['semantic']==t)) for t in targets)
                frames.append(dict(pose=pose.copy(),depth=depth.copy(),gt_depth=gt['depth'].copy(),
                    semantic=gt['semantic'].copy(),visible=visible,key=key))
                frame_keys.add(key)
        with np.load(support['support_path']) as data:
            points=data['points_mtu_xzy'];shape=data['mask_shape'];mask=np.unpackbits(data['mask_packed'],axis=0)[:int(shape[0])].astype(bool)
            assert mask.shape==tuple(shape)
        labels,errors=point_labels(points,frames)
        observed=any(f['visible']>=231 for f in frames)
        current_key=support.get('current_observation_key',key)
        current_frame=next(f for f in frames if f['key']==current_key)
        positives,candidates,arms=score_candidates(pair,mask,labels,targets,observed)
        result=dict(schema='active-semantic36-evaluation/v1',identity=identity,scene=scene,
            long_history=row['long_history'],
            category=row['object_category'],controller=pair['rollout_controller'],decision_index=pair['decision_index'],
            official_target_instance_ids=sorted(targets),gt_loaded_after_predictions=True,
            observed_target=observed,current_target_visible=current_frame['visible']>=231,
            unique_model_input_views=len(frames),max_target_visible_pixels=max(f['visible'] for f in frames),
            proposal_recall=bool(positives),positive_candidates=positives,candidates=candidates,
            support_match_fraction=float((labels>=0).mean()) if len(labels) else None,
            support_match_error_max=float(errors[np.isfinite(errors)].max()) if np.isfinite(errors).any() else None,
            arms=arms,source_pair_sha256=pair['cache_sha256'],support_sha256=support['support_sha256'])
        json_write(dest,result); results.append(result)
        print(json.dumps(dict(identity=identity[:10],decision=pair['decision_index'],matched=result['support_match_fraction'],objects=len(candidates))),flush=True)
    if sim is not None:sim.close()
    json_write(out/'sensor_audits.json',audits)
    json_write(out/'evaluation_complete.json',dict(rows=len(results),identities=len(set(r['identity'] for r in results)),
        source_rows_sha256=sha(rows_path),status='complete_snapshot',results=[f'{r["identity"]}_{r["decision_index"]:04d}.json' for r in results]))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('run',type=Path);args=parser.parse_args();evaluate(args.run)
