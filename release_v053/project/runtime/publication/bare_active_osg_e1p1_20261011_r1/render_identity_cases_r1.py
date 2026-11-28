"""Diagnostic pictures only: actual recorded points and full semantic mesh, no score edits."""
from pathlib import Path
import csv,io,json,hashlib,importlib.util,itertools
import numpy as np
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from PIL import Image
H=Path(__file__).resolve().parent;O=H/'identity_visual_r1'
G=H.parent/'bare_understanding_iou_e1p1_20261009_r1'
SCENES=['DYehNKdT76V','HY1NcmCgn3n','yr17PDCnDDW']
FP=FontProperties(fname='/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc')
ZH={'couch':'沙发','pillow':'枕头','chair':'椅子','arch':'拱形结构','table':'桌子'}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False))
def thin(p,n):return p[np.linspace(0,len(p)-1,min(n,len(p)),dtype=int)] if len(p) else p
def loadmesh(path,ids,M,boxes):
    j,b=M.glb(path);ann={}
    for row in list(csv.reader(io.StringIO(path.with_suffix('.txt').read_text())))[1:]:
        if row and int(row[0]) in ids:ann[int(row[1],16)]=int(row[0])
    out={i:[] for i in ids};axis=np.array([[1,0,0],[0,0,1],[0,-1,0]])
    for mesh,t in M.transforms(j):
        for prim in j['meshes'][mesh]['primitives']:
            a=prim['attributes'];p=M.accessor(j,b,a['POSITION']).astype(float);rgb=M.srgb8(M.accessor(j,b,a['COLOR_0'])[:,:3]);colors=(rgb[:,0]<<16)|(rgb[:,1]<<8)|rgb[:,2]
            ix=np.unique(M.accessor(j,b,prim['indices'],False).ravel()) if 'indices' in prim else np.arange(len(p))
            p=(p[ix]@t[:3,:3].T+t[:3,3])@axis.T;colors=colors[ix]
            for color,i in ann.items():
                q=p[colors==color]
                if len(q):out[i].append(q)
    out={i:np.concatenate(v) if v else np.empty((0,3)) for i,v in out.items()}
    for i,p in out.items():
        assert len(p),('missing instance mesh',i)
        box=boxes[str(i)];c=np.asarray(box['center']);s=np.asarray(box['size'])
        assert np.allclose((p.min(0)+p.max(0))/2,c,atol=1e-5) and np.allclose(p.max(0)-p.min(0),s,atol=1e-5)
    return out
def projection(p,pose,depth):
    h,w=depth.shape;cam=(p-pose[:3,3])@pose[:3,:3];z=-cam[:,2];f=w/2/np.tan(np.radians(42)/2)
    u=f*cam[:,0]/np.maximum(z,1e-9)+w/2-.5;v=-f*cam[:,1]/np.maximum(z,1e-9)+h/2-.5
    valid=(z>.03)&(u>=0)&(u<w)&(v>=0)&(v<h);ii=np.flatnonzero(valid)
    return u[ii],v[ii],z[ii],ii
def main():
    assert not O.exists();O.mkdir();save(O/'launch.json',dict(script_sha256=sha(__file__),source_code_sha256=sha(G/'gt_glb_v3.py'),scenes=SCENES,only_visualization=True))
    spec=importlib.util.spec_from_file_location('fixed_glb',G/'gt_glb_v3.py');M=importlib.util.module_from_spec(spec);spec.loader.exec_module(M)
    rows=json.loads((H/'identity_match_r1/per_episode.json').read_text());index=[]
    for scene in SCENES:
        print('processing',scene,flush=True);r=next(x for x in rows if x['scene']==scene and x['arm']=='e1p1');ident=r['identity'];dec=r['decision'];d=O/scene;d.mkdir()
        metas=[]
        for f in (H/'e1p1/runs').glob('*/understanding/active_decisions.jsonl'):
            for line in f.open():
                m=json.loads(line)
                if m['identity']==ident and m['decision']==dec:metas.append(m)
        assert len(metas)==1;m=metas[0];assert sha(m['points_path'])==r['points_sha256'];z=np.load(m['points_path']);pred=[z['native_world'],z['selected_world']]
        boxes=json.loads((G/'gt_boxes_glb_v3'/f'{scene}.json').read_text())['objects']
        ids={s['association']['id'] for s in r['sources'].values() if s['association']['id'] is not None}
        for s in r['sources'].values():
            counts=s['geometry']['counts'];targets=[i for i in r['target_ids'] if counts.get(str(i),0)>0]
            if targets:ids.add(max(targets,key=lambda i:counts[str(i)]))
        path=list(M.ASSETS.glob('*/'+scene+'.semantic.glb'));assert len(path)==1;mesh=loadmesh(path[0],ids,M,boxes)
        colors={i:('#D49A19' if i in r['target_ids'] else '#A85D96') for i in ids}
        # Pick a recorded view using visible projected mesh vertices, not experiment score.
        manifest=[json.loads(x) for x in Path(m['observed_frame_manifest']).read_text().splitlines()][:m['observed_frame_count']]
        samples=np.concatenate([thin(mesh[i],3000) for i in ids]);best=None
        for f in manifest:
            pose=np.asarray(f['sensor_pose_c2w']).reshape(4,4);fake=np.empty(f['depth_shape']);u,v,zz,jj=projection(samples,pose,fake)
            framepath=Path(m['observed_frame_manifest']).parent.parent/'observed_frames'/ident/f['file']
            if not len(jj):continue
            with np.load(framepath) as fr:depth=fr['depth']
            iu=np.rint(u).astype(int).clip(0,depth.shape[1]-1);iv=np.rint(v).astype(int).clip(0,depth.shape[0]-1)
            score=int((np.abs(zz-depth[iv,iu])<=.10).sum())
            if best is None or score>best[0]:best=score,f,framepath
        assert best is not None;_,f,framepath=best;assert sha(framepath)==f['file_sha256']
        with np.load(framepath) as fr:rgb=fr['rgb'].copy();depth=fr['depth'];pose=fr['sensor_pose_c2w']
        assert rgb.ndim==3 and rgb.shape[2]>=3
        rgb=rgb[:,:,:3]
        if rgb.dtype!=np.uint8:
            assert rgb.max()<=1 and rgb.min()>=0;rgb=np.rint(rgb*255).astype(np.uint8)
        Image.fromarray(rgb).save(d/'original_rgb.png')
        fig,axs=plt.subplots(1,2,figsize=(11,8),dpi=140)
        for ax in axs:ax.imshow(rgb);ax.set_xlim(0,rgb.shape[1]);ax.set_ylim(rgb.shape[0],0);ax.axis('off')
        axs[0].set_title('原始RGB：模型实际收到的图像',fontproperties=FP)
        axs[1].set_title('同一RGB：真实实例表面与评测定位点',fontproperties=FP)
        for i in sorted(ids):
            u,v,zz,jj=projection(thin(mesh[i],8000),pose,depth);iu=np.rint(u).astype(int).clip(0,depth.shape[1]-1);iv=np.rint(v).astype(int).clip(0,depth.shape[0]-1);vis=np.abs(zz-depth[iv,iu])<=.10
            label=ZH.get(boxes[str(i)]['category'],boxes[str(i)]['category'])+f' #{i}'
            axs[1].scatter(u[vis],v[vis],s=3,c=colors[i],alpha=.5,label=label+'（真实几何投影）')
        for k,(name,s) in enumerate(r['sources'].items()):
            point=np.asarray(s['location'])[None];u,v,zz,jj=projection(point,pose,depth)
            if len(jj):axs[1].scatter(u,v,s=140,marker='x' if k==0 else '*',c='#2469A0' if k==0 else '#D44732',linewidths=2,label=('原生' if k==0 else '点云')+'评测定位点（投影，可能遮挡）')
        axs[1].legend(prop=FP,loc='lower left',fontsize=9);fig.suptitle(scene+' ｜ 决策 '+str(dec)+' ｜ 历史视图 '+str(f['seq']),fontproperties=FP)
        fig.tight_layout();fig.savefig(d/'rgb_with_instances.png');plt.close(fig)
        allp=np.concatenate([*pred,*mesh.values()]);lo=allp.min(0);hi=allp.max(0);ctr=(lo+hi)/2;span=np.maximum(hi-lo,.5)*1.1
        fig=plt.figure(figsize=(15,11),dpi=130)
        for k,title in enumerate(('同状态原生候选实际点','原部署实际点云簇')):
            for row in (0,1):
                ax=fig.add_subplot(2,2,row*2+k+1,projection='3d' if row==0 else None)
                for i in sorted(ids):
                    q=thin(mesh[i],10000);label=ZH.get(boxes[str(i)]['category'],boxes[str(i)]['category'])+f' #{i}'
                    if row==0:ax.scatter(q[:,0],q[:,2],q[:,1],s=3,c=colors[i],alpha=.4,label=label+'真实表面')
                    else:ax.scatter(q[:,0],q[:,2],s=4,c=colors[i],alpha=.4,label=label+'真实表面')
                p=thin(pred[k],18000);loc=np.asarray(list(r['sources'].values())[k]['location'])
                if row==0:
                    ax.scatter(p[:,0],p[:,2],p[:,1],s=2,c='#2469A0',alpha=.4,label='实际选中点');ax.scatter(*loc[[0,2,1]],s=150,c='#D44732',marker='*',label='评测定位点（中位数）')
                    ax.set_xlim(ctr[0]-span[0]/2,ctr[0]+span[0]/2);ax.set_ylim(ctr[2]-span[2]/2,ctr[2]+span[2]/2);ax.set_zlim(ctr[1]-span[1]/2,ctr[1]+span[1]/2);ax.set_box_aspect(span[[0,2,1]]);ax.view_init(25,-55);ax.set_zlabel('高度Y (m)')
                else:
                    ax.scatter(p[:,0],p[:,2],s=2,c='#2469A0',alpha=.4,label='实际选中点');ax.scatter(loc[0],loc[2],s=150,c='#D44732',marker='*',label='评测定位点')
                    for i in sorted(ids):
                        c=np.asarray(boxes[str(i)]['center']);s=np.asarray(boxes[str(i)]['size']);x0,z0=(c-s/2)[[0,2]];x1,z1=(c+s/2)[[0,2]]
                        ax.plot([x0,x1,x1,x0,x0],[z0,z0,z1,z1,z0],c=colors[i],ls='--',lw=1.2)
                    ax.set_xlim(ctr[0]-span[0]/2,ctr[0]+span[0]/2);ax.set_ylim(ctr[2]-span[2]/2,ctr[2]+span[2]/2);ax.set_aspect('equal')
                ax.set_xlabel('X (m)');ax.set_ylabel('Z (m)');ax.set_title(title+('：三维叠加' if row==0 else '：顶部视角，虚线为匹配框'),fontproperties=FP);ax.legend(prop=FP,fontsize=8,loc='best')
        fig.suptitle(scene+' ｜ 同一状态、同一观察历史；未改变模型选择',fontproperties=FP,fontsize=16);fig.tight_layout(rect=[0,.02,1,.96]);fig.savefig(d/'actual_points_and_true_objects.png');plt.close(fig)
        diagnostics={}
        for name,s in r['sources'].items():
            loc=np.asarray(s['location']);diagnostics[name]={}
            for i in sorted(ids):
                c=np.asarray(boxes[str(i)]['center']);size=np.asarray(boxes[str(i)]['size']);di=float(cKDTree(mesh[i]).query(loc)[0]);inside=bool((np.abs(loc-c)<=size/2+1e-6).all())
                diagnostics[name][str(i)]=dict(category=boxes[str(i)]['category'],median_inside_matching_box=inside,distance_to_nearest_mesh_vertex_m=di,selected_points_within_10cm_vertex_fraction=float(np.mean(cKDTree(mesh[i]).query(pred[0 if name=='native' else 1])[0]<=.1)))
        item=dict(scene=scene,identity=ident,decision=dec,instance_ids=sorted(ids),frame_seq=f['seq'],frame_sha256=f['file_sha256'],frame_key=f['key'],selected_view='max_visible_projected_mesh_vertices_over_recorded_prefix; no score selection',mesh_sha256=sha(path[0]),point_sha256=r['points_sha256'],geometry_bounds_equal_previous=True,diagnostics=diagnostics,original_identity_result=r,notes='Nearest vertex distance is diagnostic, not exact mesh-surface distance. True mesh vertices sampled only for display; no score recomputation.')
        save(d/'evidence.json',item);index.append(item);print('complete',scene,flush=True)
    save(O/'index.json',index)
if __name__=='__main__':main()
