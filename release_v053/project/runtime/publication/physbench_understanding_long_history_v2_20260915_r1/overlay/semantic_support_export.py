"""Policy-side export ONLY. No GT asset access, semantic labels, or RNG usage."""
import os, shutil, hashlib, json
from pathlib import Path
import numpy as np

_episode_views={}
_current_keys={}

def record_views(identity,images,depths,poses,positions):
    """Retain every actual policy observation, including initial target-free scan."""
    root=Path(os.environ['NAV3R_UNDERSTANDING_OUTPUT'])/'observed_frames'/identity
    root.mkdir(parents=True,exist_ok=True)
    views=_episode_views.setdefault(identity,{})
    for rgb,depth,pose,pos in zip(images,depths,poses,positions):
        key=hashlib.sha256(pose.tobytes()+depth.tobytes()).hexdigest()
        if key not in views:
            path=root/(key+'.npz')
            if path.exists():raise FileExistsError(path)
            np.savez_compressed(path,rgb=rgb,depth=depth,sensor_pose_c2w=pose,agent_position=pos)
            views[key]=str(path)
        _current_keys[identity]=key

def export_support(manager, pair, observation_path, poses, category):
    root=Path(os.environ['NAV3R_UNDERSTANDING_OUTPUT'])/'semantic_support'
    root.mkdir(exist_ok=True)
    identity=pair['episode_identity_sha256']; step=pair['decision_index']
    stem=f'{identity}_{step:04d}'
    support=root/(stem+'.npz'); obs=root/(stem+'_rgbd.npz')
    if support.exists() or obs.exists(): raise FileExistsError(stem)
    mask=np.asarray(manager.object_mask,dtype=bool)
    real=np.asarray(pair['candidate_is_object'],dtype=bool)
    assert np.array_equal(np.flatnonzero(real),np.arange(mask.shape[1])), 'object candidate order mismatch'
    points=np.asarray(manager.point_cloud[:,:3],dtype=np.float32)
    assert len(points)==len(mask)
    np.savez_compressed(support,points_mtu_xzy=points,
        mask_packed=np.packbits(mask,axis=0),mask_shape=np.array(mask.shape),
        boxes_mtu_xzy=np.asarray(manager.object_box,dtype=np.float32))
    shutil.copyfile(observation_path,obs)
    return dict(support_path=str(support),observation_path=str(obs),
        support_sha256=hashlib.sha256(support.read_bytes()).hexdigest(),
        observation_sha256=hashlib.sha256(obs.read_bytes()).hexdigest(),
        point_count=len(points),object_candidate_count=mask.shape[1],
        poses_count=len(poses),category=category,
        original_merged_mask_support=True,gt_not_loaded=True,
        all_observed_frame_paths=list(_episode_views[identity].values()),
        current_observation_key=_current_keys[identity])
