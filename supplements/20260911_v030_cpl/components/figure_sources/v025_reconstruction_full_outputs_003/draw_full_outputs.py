"""Fill the 17 locked original slots with matched real predictions, never AI imagery."""
from pathlib import Path
import argparse, hashlib, importlib.util, json
import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'v025_reconstruction_faithful_001'
spec=importlib.util.spec_from_file_location('locked_architecture',OLD/'draw_faithful.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
SOURCE=ROOT/'remote_outputs/full_predictions.npz'
MANIFEST=json.loads((ROOT/'remote_outputs/export_manifest.json').read_text(encoding='utf-8'))
assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()==MANIFEST['full_predictions_sha256']
assert all(v['exact_equal'] for v in MANIFEST['old_archive_comparison'].values())
data=np.load(SOURCE)
xyz=data['world_points'][0].astype(float)
rgb=(np.clip(data['images'][0].transpose(0,2,3,1),0,1)*255).round().astype('uint8')
depth=data['depth'][0,...,0]
gc=data['world_points_conf'][0]
dc=data['depth_conf'][0]
valid=np.isfinite(xyz).all(-1)
PALETTE=np.array([[68,1,84],[68,57,131],[49,104,142],[33,145,140],[53,183,121],[144,215,67],[253,231,37]],float)
CAM_COLORS=base.TIME+['#D28CAE','#62B8B0']

def colorize(values, limits):
    lo,hi=limits
    t=np.clip((np.log(values)-np.log(lo))/(np.log(hi)-np.log(lo)),0,1)
    return np.stack([np.interp(t,np.linspace(0,1,len(PALETTE)),PALETTE[:,i]) for i in range(3)],-1).round().astype('uint8')

def project(p,yaw=-65,elev=12):
    a,e=np.deg2rad([yaw,elev])
    right=np.array([np.cos(a),0,-np.sin(a)])
    f=np.array([np.sin(a),0,np.cos(a)])
    up=np.array([0,-1,0])*np.cos(e)+f*np.sin(e)
    forward=f*np.cos(e)-np.array([0,-1,0])*np.sin(e)
    return np.stack([p@right,-p@up],axis=-1),p@forward

def camera_vertices(i):
    # Native view-frustum overlay from the SAME run's predicted K and world-to-camera pose.
    ext=data['predicted_extrinsic'][0,i]
    pose=np.eye(4);pose[:3]=ext;pose=np.linalg.inv(pose)
    K=data['predicted_intrinsic'][0,i]
    h,w=depth.shape[1:]
    pixels=np.array([[0,0,1],[w-1,0,1],[w-1,h-1,1],[0,h-1,1]],float)
    distance=.11*float(np.max(np.ptp(xyz.reshape(-1,3),axis=0)))
    corners=(pixels@np.linalg.inv(K).T)*distance
    vertices=np.concatenate([np.zeros((1,3)),corners])@pose[:3,:3].T+pose[:3,3]
    return vertices

def render_points(p, colors, size, bounds=None, yaw=-65,elev=12):
    xy,z=project(p,yaw,elev)
    if bounds is None:bounds=(xy.min(0),xy.max(0))
    lo,hi=map(np.asarray,bounds);center=(lo+hi)/2
    extent=np.maximum(hi-lo,1e-6)*1.075
    scale=min((size[0]-14)/extent[0],(size[1]-14)/extent[1])
    pix=np.rint((xy-center)*scale+np.array(size)/2).astype(int)
    ok=((pix>=2)&(pix<np.array(size)-3)).all(-1)
    pix,colors,z=pix[ok],colors[ok],z[ok]
    order=np.argsort(z)[::-1];pix,colors,z=pix[order],colors[order],z[order]
    w,h=size;out=np.full((h,w,3),255,dtype='uint8');zb=np.full((h,w),np.inf)
    # Point splats only: no triangulation, surface completion, ICP, or outlier deletion.
    for dx,dy in [(0,0),(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(1,-1),(-1,1),(1,1)]:
        xx,yy=pix[:,0]+dx,pix[:,1]+dy
        _,rev=np.unique((yy*w+xx)[::-1],return_index=True);ix=len(xx)-1-rev
        ix=ix[z[ix]<zb[yy[ix],xx[ix]]]
        out[yy[ix],xx[ix]]=colors[ix];zb[yy[ix],xx[ix]]=z[ix]
    return Image.fromarray(out),{'center':center.tolist(),'scale':float(scale),'size':list(size),'yaw':yaw,'elev':elev}

def make(zh, round_no, yaw, elev):
    s=base.build(zh=zh,real=False)
    old_core={ident:(tag,dict(v)) for tag,ident,v in s.items if tag!='image' and not(tag=='text' and (v['value'].startswith('Architecture updated') or v['value'].startswith('结构已更新')))}
    slots={ident:{k:v[k] for k in ['x','y','w','h']} for tag,ident,v in s.items if tag=='image'}
    out=ROOT/f'round_{round_no:02d}';assets=out/'assets';assets.mkdir(parents=True,exist_ok=True)
    ranges={'global_confidence':[float(gc.min()),float(gc.max())],
            'depth_confidence':[float(dc.min()),float(dc.max())],
            'depth':[float(depth.min()),float(depth.max())]}
    gc_rgb=colorize(gc,ranges['global_confidence']);dc_rgb=colorize(dc,ranges['depth_confidence'])
    gray=(20+220*np.clip((depth-depth.min())/(depth.max()-depth.min()),0,1)).round().astype('uint8')
    cameras=[camera_vertices(i) for i in range(5)]
    xy,_=project(np.concatenate([xyz[valid],*cameras]),yaw,elev)
    common_bounds=(xy.min(0),xy.max(0))
    new=[];records=[];frustum_overlays=[]
    for tag,ident,v in s.items:
        if tag=='text' and (v['value'].startswith('Architecture updated') or v['value'].startswith('结构已更新')):continue
        if tag!='image':new.append((tag,ident,v));continue
        vv=dict(v);idx=int(ident.rsplit('-',1)[-1]);size=(round(v['w']*4),round(v['h']*4))
        transform=None
        if ident.startswith('rgb-view'):
            im=ImageOps.pad(Image.fromarray(rgb[idx-1]),size,method=Image.Resampling.LANCZOS,color='white')
            source='images';display='full preprocessed RGB, aspect preserved, not center cropped'
        elif ident.startswith(('global-','conf_global-')):
            i=idx-1;p=xyz[i][valid[i]]
            source='world_points_conf' if ident.startswith('conf_') else 'world_points'
            colors=gc_rgb[i][valid[i]] if ident.startswith('conf_') else rgb[i][valid[i]]
            im,transform=render_points(p,colors,size,yaw=yaw,elev=elev)
            display='direct point-head map, orthographic RGB or confidence-colored splats'
        elif ident.startswith(('local-','conf_local-')):
            source='depth_conf' if ident.startswith('conf_') else 'depth'
            arr=dc_rgb[idx-1] if ident.startswith('conf_') else np.repeat(gray[idx-1,...,None],3,-1)
            im=ImageOps.pad(Image.fromarray(arr),size,method=Image.Resampling.LANCZOS,color='white')
            display='direct depth-head output; full image, no geometry derivation'
        elif ident.startswith('incremental-render'):
            p=xyz[:idx][valid[:idx]];colors=rgb[:idx][valid[:idx]]
            im,transform=render_points(p,colors,size,common_bounds,yaw,elev)
            source='world_points';display=f'first {idx} point-head maps accumulated; common view and bounds'
            for i in range(idx):
                cam_xy,_=project(cameras[i],yaw,elev)
                pix=(cam_xy-np.array(transform['center']))*transform['scale']+np.array(size)/2
                canvas_xy=pix/np.array(size)*[v['w'],v['h']]+[v['x'],v['y']]
                frustum_overlays.append((idx,i,canvas_xy))
        else:raise ValueError(ident)
        path=assets/(ident+'.png');im.save(path);vv['path']=str(path)
        new.append((tag,ident,vv))
        records.append({'id':ident,'bbox':slots[ident],'field':source,'display':display,
                        'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'projection':transform})
    s.items=new;s.labels=[b for b in s.labels if not(b['text'].startswith('Architecture updated') or b['text'].startswith('结构已更新'))]
    for n,i,vs in frustum_overlays:
        for k,(a,b) in enumerate([(0,1),(0,2),(0,3),(0,4),(1,2),(2,3),(3,4),(4,1)]):
            s.line([vs[a],vs[b]],color=CAM_COLORS[i],sw=1.6,id=f'camera-{n}-{i}-{k}')
    for i in range(1,4):
        b=slots[f'rgb-view-{i}']
        for j in range(1,7):
            x=b['x']+b['w']*j/7;s.line([(x,b['y']),(x,b['y']+b['h'])],color='#FFFFFF',sw=.9,id=f'rgb-grid-{i}-col-{j}')
        for j in range(1,5):
            y=b['y']+b['h']*j/5;s.line([(b['x'],y),(b['x']+b['w'],y)],color='#FFFFFF',sw=.9,id=f'rgb-grid-{i}-row-{j}')
    s.text(20,970,'Confidence (log):','置信度（对数）：',size=22,color=base.GRAY,id='confidence-legend-label')
    s.text(211,970,'low','低',size=22,color=base.GRAY,id='confidence-low')
    for i in range(50):
        val=np.stack([np.interp(i/49,np.linspace(0,1,len(PALETTE)),PALETTE[:,c]) for c in range(3)]).round().astype(int)
        color='#'+''.join(f'{v:02x}' for v in val)
        s.rect(255+i*2.4,955,3,14,color,None,id=f'confidence-bar-{i}')
    s.text(390,970,'high','高',size=22,color=base.GRAY,id='confidence-high')
    s.text(468,970,'Real five-view outputs; two/five panels accumulate subsets of one offline run.',
           '真实五视图输出；双视图与五视图面板累积同一次离线运行的子集。',size=22,color=base.GRAY,id='provenance-note')
    assert {ident:(tag,v) for tag,ident,v in s.items if ident in old_core}==old_core
    name='cc_stream3r_full_'+('zh' if zh else 'en')
    s.save(out,name)
    contract={'original_architecture_elements_unchanged':len(old_core),'original_slots_unchanged':slots,
              'all_17_slots_filled':len(records)==17,'missing_placeholders':0,'direct_output_fields':True,
              'native_camera_frustums':len(frustum_overlays),'input_grid_schematic':True,
              'confidence_scale':'sequential, logarithmic, same min/max across all five views within each head; not probabilities',
              'scales':ranges,'projection':{'yaw':yaw,'elevation':elev,'common_limits_for_accumulation':True},
              'records':records,'source_archive_exact_reproduced':True,
              'warning':'The large panels visualize direct global point-head outputs, NOT evaluator depth-unprojected geometry. This illustration is not a reconstruction-error comparison.'}
    (out/(name+'.contract.json')).write_text(json.dumps(contract,ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--round',type=int,required=True)
    ap.add_argument('--yaw',type=float,default=-65);ap.add_argument('--elev',type=float,default=12);a=ap.parse_args()
    for zh in [False,True]:make(zh,a.round,a.yaw,a.elev)
