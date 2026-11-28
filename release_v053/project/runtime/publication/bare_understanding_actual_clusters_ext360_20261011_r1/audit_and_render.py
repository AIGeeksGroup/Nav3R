"""EXT360 copy (2026-10-11) of the original 2026-10-11 actual-clusters package file audit_and_render.py; string patches listed in build/build_manifest_clusters.json (+ build_manifest_clusters_fix1.json).
Paths via --scores/--replay/--out, counts from the data.  Read-only independent score audit and deterministic actual-point figures."""
from pathlib import Path
import hashlib,json
import numpy as np
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from PIL import Image,ImageDraw,ImageFont
H=Path(__file__).resolve().parent
S=H/'scores_actual_r1'
O=H/'delivery_r1'
FONT='/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc'
FP=FontProperties(fname=FONT)
CATS={'bed':'床','chair':'椅子','sofa':'沙发','plant':'植物','toilet':'马桶','tv_monitor':'电视'}
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def score(pred,target):
    n=int(pred.sum());t=int(target.sum());hit=int((pred&target).sum())
    return {'overlap':hit/(n+t-hit) if n+t-hit else 0.,'precision':hit/n if n else 0.,'recall':hit/t if t else 0.}
def thin(x,limit):return x[np.linspace(0,len(x)-1,min(len(x),limit),dtype=int)] if len(x) else x
def main():
    global S,O
    import argparse;ap=argparse.ArgumentParser();ap.add_argument('--scores',default=str(S));ap.add_argument('--replay',required=True);ap.add_argument('--out',default=str(O));ap.add_argument('--expect-scenes',type=int,default=36);cli=ap.parse_args()
    S=Path(cli.scores);O=Path(cli.out).resolve();assert H in O.parents,'outputs only inside this package'
    assert not O.exists();O.mkdir();(O/'figures').mkdir()
    rows=[json.loads(l) for l in (S/'state_scores.jsonl').read_text().splitlines()]
    summary=json.loads((S/'summary.json').read_text());assert len(rows)==summary['states']
    diffs=[];checks=0;unmatched={a:[] for a in ['baseline','point']}
    by={(r['identity'],r['decision']):r for r in map(json.loads,(Path(cli.replay)/'deployment.jsonl').read_text().splitlines())}
    for r in rows:
        p=Path(r['point_sets_path']);assert digest(p)==r['point_sets_sha256']
        z=np.load(p);x=z['reference_points'];ids=z['reference_instance'];targets=z['target_ids']
        masks={}
        for a in ['baseline','point']:
            pts=z[a+'_actual_points'];assert np.isfinite(pts).all()
            mask=cKDTree(pts).query(x)[0]<=.10 if len(pts) else np.zeros(len(x),bool)
            assert np.array_equal(mask,z[a+'_reference_mask']);masks[a]=mask
            target=np.isin(ids,targets);cat=score(mask,target)
            candidates=[(int(i),score(mask,ids==i)) for i in targets]
            ins=max(candidates,key=lambda v:(v[1]['overlap'],-v[0]))[1] if candidates else score(mask,np.zeros(len(x),bool))
            for scope,value in [('category',cat),('instance',ins)]:
                for key,val in value.items():assert abs(val-r['metrics']['0.1'][a][scope][key])<1e-12
            if len(pts):unmatched[a].append(float(np.mean(cKDTree(x).query(pts)[0]>.10)) if len(x) else 1.)
            checks+=1
        if not r['point_selected']:assert np.array_equal(z['baseline_actual_points'],z['point_actual_points'])
        if r['visible']:diffs.append(r['metrics']['0.1']['point']['instance']['overlap']-r['metrics']['0.1']['baseline']['instance']['overlap'])
    visible=[r for r in rows if r['visible']];scenes=sorted({r['scene'] for r in rows});assert len(scenes)==cli.expect_scenes
    rng=np.random.default_rng(42);w=rng.multinomial(len(scenes),np.ones(len(scenes))/len(scenes),size=10000)
    counts=np.array([sum(r['scene']==s for r in visible) for s in scenes])
    for scope in ['instance','category']:
        for metric in ['overlap','precision','recall','success25','success50']:
            def f(r,a):
                v=r['metrics']['0.1'][a][scope]
                return float(v['overlap']>(.25 if metric=='success25' else .50)) if metric.startswith('success') else v[metric]
            t=np.array([[sum(f(r,a) for r in visible if r['scene']==s) for a in ['baseline','point']] for s in scenes])
            means=t.sum(0)/counts.sum();rep=w@t/(w@counts)[:,None];ci=np.quantile(rep[:,1]-rep[:,0],[.025,.975])
            old=summary['radii']['0.1'][scope][metric]
            assert np.allclose(means,[old['baseline'],old['point']],atol=1e-12)
            assert np.allclose(ci,old['ci95'],atol=1e-12)
    audit={'states':len(rows),'visible':len(visible),'array_checks':checks,'primary_means_and_bootstrap_independently_equal':True,'instance_overlap_improved':sum(d>1e-12 for d in diffs),'instance_overlap_worsened':sum(d<-1e-12 for d in diffs),'instance_overlap_unchanged':sum(abs(d)<=1e-12 for d in diffs),'native_from_head_cache':sum(r.get('native_source','deployment_replay')!='deployment_replay' for r in rows),'unmatched_predicted_point_fraction_state_mean':{a:float(np.mean(v)) for a,v in unmatched.items()},'notes':'unmatched fractions are supplementary, exclude empty predictions; primary scores are reference-surface masks, not raw predicted-point purity'}
    (O/'independent_audit.json').write_text(json.dumps(audit,indent=2))
    index=[]
    for scene in scenes:
        rr=sorted([r for r in rows if r['scene']==scene],key=lambda r:(r['identity'],r['decision']))
        r=next((r for r in rr if r['point_selected']),rr[0]);z=np.load(r['point_sets_path']);x=z['reference_points'];target=np.isin(z['reference_instance'],z['target_ids']);gold=x[target]
        pred=[z[a+'_actual_points'] for a in ['baseline','point']]
        allp=np.concatenate([gold,*pred]) if len(gold)+sum(map(len,pred)) else np.zeros((1,3))
        lo=allp.min(0);hi=allp.max(0);center=(lo+hi)/2;span=np.maximum(hi-lo,.5)*1.12
        fig=plt.figure(figsize=(14,11),dpi=120)
        for j,(arm,title) in enumerate([('baseline','MTU3D：原候选实际点'),('point','MTU3D＋点云：实际选点')]):
            pts=pred[j];ax=fig.add_subplot(2,2,j+1,projection='3d')
            g=thin(gold,12000);p=thin(pts,12000)
            if len(g):ax.scatter(g[:,0],g[:,2],g[:,1],s=2,c='#D49A19',alpha=.30,label='真实目标表面')
            if len(p):ax.scatter(p[:,0],p[:,2],p[:,1],s=2,c='#2469A0',alpha=.65,label='实际选中的点')
            ax.set_xlim(center[0]-span[0]/2,center[0]+span[0]/2);ax.set_ylim(center[2]-span[2]/2,center[2]+span[2]/2);ax.set_zlim(center[1]-span[1]/2,center[1]+span[1]/2);ax.set_box_aspect(span[[0,2,1]])
            ax.view_init(25,-55);ax.set_title(title+'（'+str(len(pts))+'点）',fontproperties=FP,fontsize=14);ax.set_xlabel('X (m)');ax.set_ylabel('Z (m)');ax.set_zlabel('Y (m)')
            if len(g) or len(p):ax.legend(prop=FP,loc='upper left',fontsize=9)
            ax2=fig.add_subplot(2,2,j+3)
            mask=z[arm+'_reference_mask'];groups=[(target&~mask,'#D49A19','真实目标：未找到'),(target&mask,'#2469A0','真实目标：已找到'),(~target&mask,'#BD674B','非目标：多选')]
            for m,col,label in groups:
                v=thin(x[m],12000)
                if len(v):ax2.scatter(v[:,0],v[:,2],s=2,c=col,alpha=.65,label=label)
            ax2.set_xlim(center[0]-span[0]/2,center[0]+span[0]/2);ax2.set_ylim(center[2]-span[2]/2,center[2]+span[2]/2);ax2.set_aspect('equal',adjustable='box');ax2.set_xlabel('X (m)');ax2.set_ylabel('Z (m)')
            val=r['metrics']['0.1'][arm]['category'];ax2.set_title('同类目标点重合 %.2f%%；找全 %.2f%%'%(100*val['overlap'],100*val['recall']),fontproperties=FP,fontsize=13)
            handles,_=ax2.get_legend_handles_labels()
            if handles:ax2.legend(prop=FP,loc='best',markerscale=4)
        status='原部署确实选用点云候选' if r['point_selected'] else '原部署未选用点云，两组保持一致'
        fig.suptitle('场景 '+scene+' ｜ '+CATS[r['category']]+' ｜ 步数 '+str(r['step'])+'\n'+status,fontproperties=FP,fontsize=17)
        fig.text(.5,.02,'上排：实际点簇与真实目标表面；下排：同一参考表面上找到、漏掉及多选的点（10厘米匹配）。\n两组视角与尺度一致；为清晰展示均匀抽点，评分仍使用全部点。无长方体选点。',ha='center',fontproperties=FP,fontsize=11)
        fig.subplots_adjust(top=.89,bottom=.1,wspace=.15,hspace=.23)
        dest=O/'figures'/f'{scene}.png';fig.savefig(dest);plt.close(fig)
        index.append({'scene':scene,'identity':r['identity'],'decision':r['decision'],'category':r['category'],'step':r['step'],'point_selected':r['point_selected'],'figure':str(dest),'source_sha256':r['point_sets_sha256']})
        print('rendered',scene,flush=True)
    (O/'figure_index.json').write_text(json.dumps(index,ensure_ascii=False,indent=2))
    font=ImageFont.truetype(FONT,24)
    for k in range((len(index)+5)//6):
        sheet=Image.new('RGB',(1260,1560),'white');draw=ImageDraw.Draw(sheet)
        for j,item in enumerate(index[k*6:k*6+6]):
            im=Image.open(item['figure']);im.thumbnail((620,490));xx=(j%2)*630;yy=(j//2)*520;sheet.paste(im,(xx,yy+25));draw.text((xx+10,yy),item['scene'],font=font,fill='black')
        sheet.save(O/f'contact_{k+1:02d}.jpg',quality=90)
    print(json.dumps(audit),flush=True)
if __name__=='__main__':main()
