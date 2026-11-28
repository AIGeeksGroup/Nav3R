"""Additive presentation revision only; recorded predictions and scores are unchanged."""
import json, importlib.util
from pathlib import Path
import numpy as np
from PIL import Image
import render_identity_cases_r1 as V
from matplotlib import font_manager

def main():
    font_manager.fontManager.addfont(V.FP.get_file())
    V.plt.rcParams['font.family'] = V.FP.get_name()
    V.O = V.H / 'identity_visual_r2'
    V.main()
    spec=importlib.util.spec_from_file_location('fixed_glb',V.G/'gt_glb_v3.py')
    M=importlib.util.module_from_spec(spec);spec.loader.exec_module(M)
    for scene in V.SCENES:
        d=V.O/scene; e=json.loads((d/'evidence.json').read_text());r=e['original_identity_result']
        metas=[json.loads(line) for f in (V.H/'e1p1/runs').glob('*/understanding/active_decisions.jsonl') for line in f.open()]
        m=next(x for x in metas if x['identity']==e['identity'] and x['decision']==e['decision'])
        assert V.sha(m['points_path'])==e['point_sha256']
        with np.load(m['points_path']) as z: pred=[z['native_world'].copy(),z['selected_world'].copy()]
        boxes=json.loads((V.G/'gt_boxes_glb_v3'/f'{scene}.json').read_text())['objects']
        mesh=V.loadmesh(next(M.ASSETS.glob('*/'+scene+'.semantic.glb')),e['instance_ids'],M,boxes)
        manifest=[json.loads(line) for line in Path(m['observed_frame_manifest']).read_text().splitlines()]
        f=next(x for x in manifest if x['seq']==e['frame_seq'])
        framepath=Path(m['observed_frame_manifest']).parent.parent/'observed_frames'/e['identity']/f['file']
        assert V.sha(framepath)==e['frame_sha256']
        with np.load(framepath) as fr: rgb=fr['rgb'].copy();depth=fr['depth'].copy();pose=fr['sensor_pose_c2w'].copy()
        rgb=np.asarray(Image.open(d/'original_rgb.png'))
        fig,axs=V.plt.subplots(1,3,figsize=(16,9),dpi=150)
        titles=['原始RGB（无叠加）','同状态原生候选：实际点投影','原部署点云簇：实际点投影']
        counts=[]
        for k,ax in enumerate(axs):
            ax.imshow(rgb);ax.axis('off');ax.set_title(titles[k],fontproperties=V.FP)
            if k==0:continue
            for i,q in mesh.items():
                u,v,z,ix=V.projection(V.thin(q,8000),pose,depth)
                iu=np.rint(u).astype(int).clip(0,depth.shape[1]-1);iv=np.rint(v).astype(int).clip(0,depth.shape[0]-1)
                vis=np.abs(z-depth[iv,iu])<=.10
                ax.scatter(u[vis],v[vis],s=4,c='#D49A19' if i in r['target_ids'] else '#A85D96',alpha=.4,label=V.ZH.get(boxes[str(i)]['category'],boxes[str(i)]['category'])+f' #{i}真实表面')
            u,v,z,ix=V.projection(pred[k-1],pose,depth)
            iu=np.rint(u).astype(int).clip(0,depth.shape[1]-1);iv=np.rint(v).astype(int).clip(0,depth.shape[0]-1)
            vis=np.abs(z-depth[iv,iu])<=.10
            counts.append(dict(source=k-1,in_image=len(ix),depth_consistent=int(vis.sum()),total=len(pred[k-1])))
            ax.scatter(u[vis],v[vis],s=3,c='#2469A0',alpha=.45,label='实际选中点（深度一致部分）')
            loc=np.asarray(list(r['sources'].values())[k-1]['location'])[None]
            u,v,z,ix=V.projection(loc,pose,depth)
            if len(ix):ax.scatter(u,v,s=150,c='#D44732',marker='*',label='评测定位点（可能被遮挡）')
            ax.legend(prop=V.FP,loc='lower left',fontsize=8)
        fig.suptitle(scene+f" ｜ 决策 {e['decision']} ｜ 历史原图 {e['frame_seq']}；二维图只显示当前视角可见部分，完整点簇见三维图",fontproperties=V.FP)
        fig.tight_layout();fig.savefig(d/'rgb_actual_points.png');V.plt.close(fig)
        V.save(d/'projection_diagnostic.json',dict(point_projection=counts,depth_tolerance_m=.1,display_only=True,no_score_change=True))
        if scene=='DYehNKdT76V':
            c=np.asarray(boxes['186']['center']);lo=c-np.array([.9,.65,.9]);hi=c+np.array([.9,.65,.9])
            fig,axs=V.plt.subplots(1,2,figsize=(12,6),dpi=170)
            for k,ax in enumerate(axs):
                for i,q in mesh.items():
                    keep=np.all((q>=lo)&(q<=hi),axis=1);q=q[keep]
                    ax.scatter(q[:,0],q[:,2],s=8,c='#D49A19' if i==180 else '#A85D96',alpha=.6,label=('沙发' if i==180 else '枕头')+'真实表面')
                    bc=np.asarray(boxes[str(i)]['center']);bs=np.asarray(boxes[str(i)]['size']);p0,p1=bc-bs/2,bc+bs/2
                    ax.plot([p0[0],p1[0],p1[0],p0[0],p0[0]],[p0[2],p0[2],p1[2],p1[2],p0[2]],c='#D49A19' if i==180 else '#A85D96',ls='--',label=('沙发' if i==180 else '枕头')+'匹配框')
                p=pred[k];keep=np.all((p>=lo)&(p<=hi),axis=1);p=p[keep]
                ax.scatter(p[:,0],p[:,2],s=6,c='#2469A0',alpha=.45,label='实际选中点')
                loc=np.asarray(list(r['sources'].values())[k]['location']);ax.scatter(loc[0],loc[2],s=160,marker='*',c='#D44732',label='评测定位点')
                ax.set_xlim(lo[0],hi[0]);ax.set_ylim(lo[2],hi[2]);ax.set_aspect('equal');ax.set_xlabel('X (m)');ax.set_ylabel('Z (m)')
                ax.set_title('同状态原生候选' if k==0 else '原部署点云簇',fontproperties=V.FP);ax.legend(prop=V.FP,loc='best')
            fig.suptitle('沙发与枕头重叠区域放大：仅裁剪显示范围，未裁剪评测点簇或修改成绩',fontproperties=V.FP)
            fig.tight_layout();fig.savefig(d/'sofa_pillow_detail.png');V.plt.close(fig)
    V.save(V.O/'presentation_revision.json',dict(script_sha256=V.sha(__file__),unchanged_scores=True,unchanged_weights=True,unchanged_selection=True,old_visualization_preserved='identity_visual_r1'))

if __name__=='__main__':main()
