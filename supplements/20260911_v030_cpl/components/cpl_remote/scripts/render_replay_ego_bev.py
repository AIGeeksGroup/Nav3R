"""Render additional smooth Ego RGB-D and BEV videos from fixed replay poses.

Intermediate views are display-only, never reconstruction or policy inputs.
The BEV background is a simulator navmesh reference used only for display.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import cv2
import habitat_sim
import imageio.v2 as imageio
import numpy as np
from habitat_sim.utils.common import quat_from_coeffs
from scipy.spatial.transform import Rotation, Slerp


def main(a):
    started=time.perf_counter()
    sys.path.insert(0,str(a.code))
    spec=importlib.util.spec_from_file_location('source_runner',a.code/'scripts/run_mtu3d_objectnav_ab.py')
    m=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=m
    spec.loader.exec_module(m)
    row=json.loads((a.output/'source_record.json').read_text())
    audit=json.loads((a.output/'capture_audit.json').read_text())
    assert audit['trajectory_audit_passed'], 'Do not render a mismatched trajectory as a faithful replay'
    poses=[]
    positions=[]
    for p in sorted((a.output/'observations').glob('*.npz')):
        with np.load(p) as d:
            poses.append(d['pose']); positions.append(d['position'])
    poses=np.array(poses); positions=np.array(positions)
    sim=m.make_simulator(scene=Path(audit['scene']),navmesh=Path(audit['navmesh']),
        gpu_index=0,width=360,height=640,hfov_deg=row['sensor_hfov_degrees'],
        scan_turn_degrees=row['initial_scan_turn_degrees'],
        navigation_turn_degrees=row['navigation_turn_degrees'],move_forward_step_m=row['move_forward_step_m'],
        allow_sliding=row['allow_sliding'])
    resolution=.04
    floor_span=float(np.ptp(positions[:,1]))
    assert floor_span < .5, 'A multi-floor case needs per-floor BEV; cannot use a single-floor map'
    top=np.asarray(sim.pathfinder.get_topdown_view(resolution,float(np.median(positions[:,1]))),dtype=bool)
    bounds=sim.pathfinder.get_bounds()
    # One fixed crop across the case, independent of success/failure.
    low=positions[:,[0,2]].min(0)-2.5
    high=positions[:,[0,2]].max(0)+2.5
    pix0=np.floor((low-np.array(bounds[0])[[0,2]])/resolution).astype(int)
    pix1=np.ceil((high-np.array(bounds[0])[[0,2]])/resolution).astype(int)
    pix0=np.maximum(pix0,0); pix1=np.minimum(pix1,[top.shape[1],top.shape[0]])
    origin=np.array(bounds[0])[[0,2]]+pix0*resolution
    crop=top[pix0[1]:pix1[1],pix0[0]:pix1[0]]
    bg=np.full((*crop.shape,3),[75,84,97],np.uint8)
    bg[crop]=[227,233,239]
    factor=min(860/bg.shape[1],590/bg.shape[0])
    bg=cv2.resize(bg,None,fx=factor,fy=factor,interpolation=cv2.INTER_NEAREST)
    xoff=(960-bg.shape[1])//2; yoff=115+(590-bg.shape[0])//2
    def point(p):
        return tuple(np.rint((p[[0,2]]-origin)/resolution*factor+[xoff,yoff]).astype(int))
    def text(img,s,xy,size=.55,color=(214,225,237)):
        cv2.putText(img,s,xy,cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)
    outputs={name:a.output/f'{name}_replay.mp4' for name in ['egoview','bev']}
    writers={name:imageio.get_writer(p,fps=30,codec='libx264',quality=8,macro_block_size=8,
        ffmpeg_params=['-pix_fmt','yuv420p','-threads','2']) for name,p in outputs.items()}
    quats=Rotation.from_matrix(poses[:,:3,:3].astype(float))
    slerp=Slerp(np.arange(len(poses)),quats)
    trail=[]
    total=0
    latest_waypoint=None
    anchor_errors=[]
    decision_by_step={d['step']:d for d in row['decision_trace']}
    for i in range(len(poses)):
        if i in decision_by_step:
            latest_waypoint=decision_by_step[i].get('target_world')
        for k in range(5):
            t=min(i+k/5,len(poses)-1)
            idx=min(i+1,len(poses)-1)
            alpha=min(k/5,1) if i<len(poses)-1 else 0
            pos=positions[i]*(1-alpha)+positions[idx]*alpha
            rot=slerp(t)
            state=habitat_sim.AgentState()
            state.position=pos
            state.rotation=quat_from_coeffs(rot.as_quat())
            sim.get_agent(0).set_state(state,reset_sensors=True)
            obs=sim.get_sensor_observations()
            rgb=np.asarray(obs['rgb'],dtype=np.uint8)[...,:3]
            depth=np.asarray(obs['depth']).squeeze()
            if k==0:
                with np.load(a.output/'observations'/f'{i:04d}.npz') as saved:
                    anchor_errors.append({'step':i,'rgb_mae':float(np.abs(rgb.astype(float)-saved['rgb']).mean()),
                        'depth_mae_m':float(np.abs(depth-saved['depth']).mean())})
                    # Original step anchors always display the audited discrete
                    # replay observations, never a numerically shifted re-render.
                    rgb=saved['rgb'].copy();depth=saved['depth'].copy()
            depth_color=cv2.cvtColor(cv2.applyColorMap(
                np.rint(np.clip(depth/5,0,1)*255).astype(np.uint8),cv2.COLORMAP_TURBO),cv2.COLOR_BGR2RGB)
            depth_color[~np.isfinite(depth)|(depth<=0)]=0
            ego=np.full((800,960,3),[19,25,34],dtype=np.uint8)
            text(ego,'Nav3R | Ego RGB-D', (30,37), .9)
            text(ego,f"Find: {row['object_category']}   |   {row['action_trace'][i]['action']}   |   Step {i+1}/{len(poses)}",(30,73),.6)
            ego[110:750,60:420]=rgb
            ego[110:750,540:900]=depth_color
            text(ego,'RGB',(60,99),.55);text(ego,'Sensor depth | 0-5 m',(540,99),.55)
            text(ego,'POST-HOC SMOOTH REPLAY | interpolated views are display-only',(30,784),.52)
            bev=np.full((800,960,3),[19,25,34],dtype=np.uint8)
            text(bev,'Nav3R | Bird\'s-eye view',(30,37),.9)
            text(bev,f"Find: {row['object_category']}   |   Step {i+1}/{len(poses)}   |   {row['action_trace'][i]['action']}",(30,73),.6)
            bev[yoff:yoff+bg.shape[0],xoff:xoff+bg.shape[1]]=bg
            trail.append(pos.copy())
            for j in range(1,len(trail)):
                cv2.line(bev,point(trail[j-1]),point(trail[j]),(32,162,197),2,cv2.LINE_AA)
            cv2.circle(bev,point(positions[0]),7,(58,193,112),-1)
            p=point(pos)
            direction= -rot.as_matrix()[:,2]
            ahead=point(pos+direction*.45)
            cv2.arrowedLine(bev,p,ahead,(220,65,88),4,cv2.LINE_AA,tipLength=.4)
            cv2.circle(bev,p,5,(220,65,88),-1)
            if latest_waypoint is not None:
                target=point(np.asarray(latest_waypoint))
                if 0<target[0]<960 and 110<target[1]<720:
                    cv2.drawMarker(bev,target,(180,75,180),cv2.MARKER_DIAMOND,14,2)
            meter=int(factor/resolution)
            cv2.line(bev,(55,730),(55+meter,730),(215,225,235),3)
            text(bev,'1 m',(60,752),.5)
            text(bev,'Green: start   Cyan: traveled path   Red: agent   Purple: selected waypoint',(230,743),.43)
            text(bev,'POST-HOC DISPLAY | navmesh background; unavailable as a high-level policy input',(30,783),.49)
            for name,img in [('egoview',ego),('bev',bev)]:
                writers[name].append_data(img)
                if i in [len(poses)//2,len(poses)-1] and k==0:
                    cv2.imwrite(str(a.output/f'{name}_preview_{i:04d}.png'),cv2.cvtColor(img,cv2.COLOR_RGB2BGR))
            total+=1
        if i%30==0:
            print(json.dumps({'step':i,'render_seconds':time.perf_counter()-started}),flush=True)
    for k in range(60):
        writers['egoview'].append_data(ego);writers['bev'].append_data(bev)
        total+=1
    for writer in writers.values(): writer.close()
    sim.close()
    result={'identity_sha256':row['identity_sha256'],'fps':30,'frames':total,
        'resolution':[960,800],'seconds':time.perf_counter()-started,
        'original_step_duration_seconds':1/6,'interpolated_views_per_action':5,
        'interpolated_observations_used_for_geometry_or_policy':False,
        'capture_audit_passed':audit['trajectory_audit_passed'],
        'floor_vertical_span_m':floor_span,'anchor_rerender_errors':anchor_errors,
        'anchor_rgb_mae_max':max(x['rgb_mae'] for x in anchor_errors),
        'anchor_depth_mae_m_max':max(x['depth_mae_m'] for x in anchor_errors),
        'bev_source':'Habitat navmesh, display-only reference; original model-selected waypoints',
        'outputs':{k:{'path':str(v),'sha256':hashlib.sha256(v.read_bytes()).hexdigest(),'bytes':v.stat().st_size} for k,v in outputs.items()}}
    (a.output/'ego_bev_manifest.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--code',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    main(p.parse_args())
