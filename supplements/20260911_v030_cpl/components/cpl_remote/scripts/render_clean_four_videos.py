"""Four borderless, unannotated videos from a previously audited fixed-action replay.

No policy execution, reconstruction changes, artificial geometry, or text overlays.
Original observations/cloud snapshots are read-only. Provenance goes in JSON only.
"""
import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import habitat_sim
import imageio.v2 as imageio
import imageio_ffmpeg
import numpy as np
from habitat_sim.utils.common import quat_from_coeffs
from scipy.spatial.transform import Rotation, Slerp


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8388608),b''):h.update(b)
    return h.hexdigest()


def main(a):
    started=time.perf_counter()
    sys.path.insert(0,str(a.code))
    spec=importlib.util.spec_from_file_location('clean_replay_original_runner',a.code/'scripts/run_mtu3d_objectnav_ab.py')
    m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
    row=json.loads((a.source/'source_record.json').read_text())
    capaudit=json.loads((a.source/'capture_audit.json').read_text())
    audit=json.loads((a.source/'three_video_consistency_audit.json').read_text())
    reconstruction=json.loads((a.source/'reconstruction_audit.json').read_text())
    assert capaudit['trajectory_audit_passed'] and audit['available_evidence_consistency_passed']
    assert row['identity_sha256']==audit['identity_sha256']==reconstruction['identity_sha256']
    assert sha(a.code/'scripts/run_mtu3d_objectnav_ab.py')==capaudit['source_runner_sha256']
    a.output.mkdir(parents=True,exist_ok=False)
    poses=[];positions=[]
    for p in sorted((a.source/'observations').glob('*.npz')):
        with np.load(p) as d:poses.append(d['pose']);positions.append(d['position'])
    poses=np.asarray(poses);positions=np.asarray(positions)
    assert len(poses)==len(reconstruction['events'])==len(row['action_trace'])
    assert float(np.ptp(positions[:,1]))<.5,'Multi-floor cases need a separate floor-aware BEV'
    h,w=row['sensor_resolution'];dh,dw=row['depth_sensor_resolution']
    sim=m.make_simulator(scene=Path(capaudit['scene']),navmesh=Path(capaudit['navmesh']),
        gpu_index=0,width=w,height=h,depth_width=dw,depth_height=dh,hfov_deg=row['sensor_hfov_degrees'],
        scan_turn_degrees=row['initial_scan_turn_degrees'],navigation_turn_degrees=row['navigation_turn_degrees'],
        move_forward_step_m=row['move_forward_step_m'],allow_sliding=row['allow_sliding'])

    # BEV fills the entire raster: no outer canvas, labels, legend or scale bar.
    resolution=.04
    top=np.asarray(sim.pathfinder.get_topdown_view(resolution,float(np.median(positions[:,1]))),dtype=bool)
    bounds=np.asarray(sim.pathfinder.get_bounds())
    low=positions[:,[0,2]].min(0)-2.5;high=positions[:,[0,2]].max(0)+2.5
    pix0=np.maximum(np.floor((low-bounds[0,[0,2]])/resolution).astype(int),0)
    pix1=np.minimum(np.ceil((high-bounds[0,[0,2]])/resolution).astype(int),[top.shape[1],top.shape[0]])
    crop=top[pix0[1]:pix1[1],pix0[0]:pix1[0]]
    bg=np.full((*crop.shape,3),[75,84,97],np.uint8);bg[crop]=[227,233,239]
    bw=960;bh=int(round(crop.shape[0]/crop.shape[1]*bw/2)*2)
    bg=cv2.resize(bg,(bw,bh),interpolation=cv2.INTER_NEAREST)
    origin=bounds[0,[0,2]]+pix0*resolution
    factor=np.array([bw/crop.shape[1],bh/crop.shape[0]])
    def point(p):return tuple(np.rint((p[[0,2]]-origin)/resolution*factor).astype(int))

    # Fixed oblique point-cloud viewpoint; all bounds are display-only.
    snapshots=sorted((a.source/'clouds').glob('*.npz'))
    assert snapshots,'No accepted reconstructed clouds'
    sampled=[]
    for p in snapshots:
        with np.load(p) as d:sampled.append(d['points'][::10])
    pts=np.concatenate(sampled);center=(pts.min(0)+pts.max(0))/2
    yaw,pitch=np.deg2rad(40),np.deg2rad(25)
    right=np.array([np.cos(yaw),0,-np.sin(yaw)])
    up=np.array([np.sin(yaw)*np.sin(pitch),np.cos(pitch),np.cos(yaw)*np.sin(pitch)])
    basis=np.stack([right,up,np.cross(right,up)],axis=1)
    view=(pts-center)@basis;vmin=view[:,:2].min(0);vmax=view[:,:2].max(0)
    middle=(vmin+vmax)/2;scale=min(1200/max(vmax[0]-vmin[0],.1),820/max(vmax[1]-vmin[1],.1))
    def cloud_frame(snapshot):
        img=np.full((900,1280,3),[19,25,34],np.uint8)
        if snapshot is None:return img
        with np.load(a.source/snapshot) as d:xyz=d['points'];colors=d['colors']
        q=(xyz-center)@basis;xy=((q[:,:2]-middle)*[scale,-scale]+[640,450]).astype(int)
        order=np.argsort(q[:,2]);x,y=xy[order].T
        valid=(x>=0)&(x<1279)&(y>=0)&(y<899);x=x[valid];y=y[valid];rgb=colors[order][valid]
        img[y,x]=rgb;img[y+1,x]=rgb;img[y,x+1]=rgb
        return img

    paths={k:a.output/f'{k}.mp4' for k in ['reconstruction','ego','bev','depth']}
    writers={k:imageio.get_writer(p,fps=30,codec='libx264',quality=8,macro_block_size=2,
        pixelformat='yuv420p',ffmpeg_params=['-threads','2']) for k,p in paths.items()}
    slerp=Slerp(np.arange(len(poses)),Rotation.from_matrix(poses[:,:3,:3].astype(float)))
    latest=None;cached=None;cloud=cloud_frame(None);trail=[];anchor_errors=[];nframes=0
    decisions={d['step']:d for d in row['decision_trace']}
    try:
        for i,event in enumerate(reconstruction['events']):
            if event['snapshot']!=cached:cached=event['snapshot'];cloud=cloud_frame(cached)
            if i in decisions:latest=decisions[i].get('target_world')
            with np.load(a.source/'observations'/f'{i:04d}.npz') as d:
                savedrgb=d['rgb'].copy();saveddepth=d['depth'].copy()
            for k in range(5):
                t=min(i+k/5,len(poses)-1);j=min(i+1,len(poses)-1);alpha=k/5 if j!=i else 0
                pos=positions[i]*(1-alpha)+positions[j]*alpha;rot=slerp(t)
                state=habitat_sim.AgentState();state.position=pos;state.rotation=quat_from_coeffs(rot.as_quat())
                sim.get_agent(0).set_state(state,reset_sensors=True);obs=sim.get_sensor_observations()
                rgb=np.asarray(obs['rgb'],np.uint8)[...,:3];depth=np.asarray(obs['depth']).squeeze()
                if k==0:
                    anchor_errors.append({'step':i,'rgb_mae':float(np.abs(rgb.astype(float)-savedrgb).mean()),
                        'depth_mae_m':float(np.abs(depth-saveddepth).mean())})
                    rgb=savedrgb;depth=saveddepth
                valid=np.isfinite(depth)&(depth>0)
                normalized=np.where(valid,np.clip(depth/5,0,1),0)
                depthrgb=cv2.cvtColor(cv2.applyColorMap(np.rint(normalized*255).astype(np.uint8),cv2.COLORMAP_TURBO),cv2.COLOR_BGR2RGB)
                depthrgb[~valid]=0
                bev=bg.copy();trail.append(pos.copy())
                for z in range(1,len(trail)):cv2.line(bev,point(trail[z-1]),point(trail[z]),(32,162,197),2,cv2.LINE_AA)
                cv2.circle(bev,point(positions[0]),7,(58,193,112),-1)
                p=point(pos);ahead=point(pos-rot.as_matrix()[:,2]*.45)
                cv2.arrowedLine(bev,p,ahead,(220,65,88),4,cv2.LINE_AA,tipLength=.4)
                cv2.circle(bev,p,5,(220,65,88),-1)
                if latest is not None:
                    target=point(np.asarray(latest))
                    if 0<=target[0]<bw and 0<=target[1]<bh:cv2.drawMarker(bev,target,(180,75,180),cv2.MARKER_DIAMOND,14,2)
                frames={'reconstruction':cloud,'ego':rgb,'bev':bev,'depth':depthrgb}
                for key,img in frames.items():
                    writers[key].append_data(img)
                    if i in [len(poses)//2,len(poses)-1] and k==0:
                        cv2.imwrite(str(a.output/f'{key}_preview_{i:04d}.png'),cv2.cvtColor(img,cv2.COLOR_RGB2BGR))
                nframes+=1
            if i%60==0:print(json.dumps({'step':i,'seconds':time.perf_counter()-started}),flush=True)
        for _ in range(60):
            for key,img in frames.items():writers[key].append_data(img)
            nframes+=1
    finally:
        for writer in writers.values():writer.close()
        sim.close()
    assert max(x['rgb_mae'] for x in anchor_errors)<.1
    assert max(x['depth_mae_m'] for x in anchor_errors)<.001
    result={'identity_sha256':row['identity_sha256'],'source_replay_directory':str(a.source),
        'source_audit_sha256':sha(a.source/'three_video_consistency_audit.json'),
        'render_script_sha256':sha(Path(__file__)),'render_seconds':time.perf_counter()-started,
        'steps':len(poses),'fps':30,'frames':nframes,'duration_seconds':nframes/30,
        'added_text':False,'added_borders':False,'rgb_in_cloud_video':False,
        'point_cloud_contains_only_original_replay_accepted_points':True,
        'interpolated_views_used_for_reconstruction_or_policy':False,
        'anchor_errors':anchor_errors,'videos':[]}
    for key,p in paths.items():
        vc=cv2.VideoCapture(str(p));count=0;fps=vc.get(cv2.CAP_PROP_FPS)
        width=int(vc.get(cv2.CAP_PROP_FRAME_WIDTH));height=int(vc.get(cv2.CAP_PROP_FRAME_HEIGHT))
        while True:
            ok,frame=vc.read()
            if not ok:break
            assert frame.shape[:2]==(height,width);count+=1
        vc.release()
        probe=subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-i',str(p)],capture_output=True,text=True)
        line=next(x.strip() for x in probe.stderr.splitlines() if 'Video:' in x)
        assert 'Video: h264' in line and 'yuv420p' in line and fps==30 and count==nframes
        result['videos'].append({'kind':key,'filename':p.name,'sha256':sha(p),'bytes':p.stat().st_size,
            'resolution':[width,height],'full_decode_passed':True,'codec_info':line})
    result['all_checks_passed']=True
    (a.output/'manifest.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k!='anchor_errors'}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--code',type=Path,required=True)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    main(p.parse_args())
