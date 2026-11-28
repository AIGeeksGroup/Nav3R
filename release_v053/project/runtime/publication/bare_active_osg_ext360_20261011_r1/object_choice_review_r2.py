"""New exploratory metrics + genuinely unfilled human review package; no replay or model edits."""
from pathlib import Path
import csv,io,json,gzip,hashlib,importlib.util,sys,time
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties,fontManager

H=Path(__file__).resolve().parent;O=H/'object_choice_review_r2';R=H.parent.parent
sys.path.insert(0,str(H));import ext360_common as CB
D=H;SEL=H/'selection360.json';S=H/'summary_r1';EXPECT=360;NSCENES=36;PLAN=H/'PREREG_ACTIVE_EXT360_ZH.md';ARMDIR={'E1':'E1','e1p1':'e1p1'}
G=H.parent/'bare_understanding_iou_e1p1_20261009_r1'
ASSETS=H.parent/'physbench_understanding_long_history_v2_20260915_r1/assets/evaluation_scene_root'
CLASSES=('bed','chair','plant','sofa','toilet','tv_monitor')
ZH={'bed':'床','chair':'椅子','plant':'植物','sofa':'沙发','toilet':'马桶','tv_monitor':'电视/显示器'}
FP=FontProperties(fname='/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc')
fontManager.addfont(FP.get_file());plt.rcParams['font.family']=FP.get_name();plt.rcParams['axes.unicode_minus']=False
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False))
def loadmod(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def norm(x):return x.strip().strip('"').casefold()
def taxonomy(scenes):
    names={};official={};rawmap={};hashes={};conflicts=[]
    for scene in scenes:
        pp=list(ASSETS.glob('*/'+scene+'.semantic.txt'));assert len(pp)==1
        ann={int(x[0]):norm(x[2]) for x in list(csv.reader(io.StringIO(pp[0].read_text())))[1:] if x}
        names[scene]=ann;hashes[str(pp[0])]=sha(pp[0])
        gp=R/'objectnav_hm3d_v2/data/datasets/objectnav_hm3d_v2/val/content'/f'{scene}.json.gz';hashes[str(gp)]=sha(gp)
        data=json.loads(gzip.open(gp,'rt').read());official[scene]={}
        for key,goals in data['goals_by_category'].items():
            for g in goals:
                c=g['object_category'];i=int(g['object_id']);assert c in CLASSES and i in ann
                official[scene].setdefault(i,set()).add(c);rawmap.setdefault(ann[i],set()).add(c)
    mapping={k:next(iter(v)) for k,v in rawmap.items() if len(v)==1}
    conflicts=[dict(raw=k,official=sorted(v)) for k,v in rawmap.items() if len(v)>1]
    return names,official,mapping,conflicts,hashes
def score_counts(counts,n,ann,mapping,target,eligible,observed):
    counts={int(k):int(v) for k,v in counts.items()};assert sum(counts.values())==n and all(v>=0 for v in counts.values())
    votes={};instance={};unknown=counts.get(-1,0);background=counts.get(0,0)
    for i,v in counts.items():
        if i<=0:continue
        assert i in ann,('unmapped semantic ID',i)
        c=mapping.get(ann[i],ann[i]);votes[c]=votes.get(c,0)+v;instance[i]=v
    order=sorted(votes.items(),key=lambda a:(-a[1],a[0]));valid=sum(votes.values())
    tie=len(order)>1 and order[0][1]==order[1][1]
    chosen=order[0][0] if order and not tie else None
    inst=sorted(instance.items(),key=lambda a:(-a[1],a[0]));itied=len(inst)>1 and inst[0][1]==inst[1][1]
    iid=inst[0][0] if inst and not itied else None
    return dict(n=n,category_votes=dict(order),dominant_category=chosen,category_correct=bool(chosen==target),
        status='empty' if n==0 else 'no_semantic_match' if not order else 'category_tie' if tie else 'assigned',
        semantic_match_fraction=valid/max(n,1),unmatched_fraction=unknown/max(n,1),background_fraction=background/max(n,1),
        top_share_of_semantic_points=order[0][1]/max(valid,1) if order else 0.,
        top_two_margin=(order[0][1]-(order[1][1] if len(order)>1 else 0))/max(valid,1) if order else 0.,
        target_share_of_all_points=votes.get(target,0)/max(n,1),
        majority_supported_correct=bool(chosen==target and votes.get(target,0)>valid*.5),
        dominant_instance=iid,eligible_instance_correct=bool(iid in eligible and iid in observed),
        geometry_error_not_removed=True)
def compare(a,b,scenes):
    a=np.asarray(a,float);b=np.asarray(b,float);delta=b-a
    return dict(n=len(a),baseline=float(a.mean()),point=float(b.mean()),difference=float(delta.mean()),ci95=CB.ci95(delta,scenes),rescue=int(((a==0)&(b==1)).sum()),harm=int(((a==1)&(b==0)).sum()))
def tests():
    ann={1:'couch',2:'pillow',3:'wall',4:'chair'};mapping={'couch':'sofa'}
    s=lambda c,n,t='sofa':score_counts(c,n,ann,mapping,t,{1},{1})
    assert s({'1':60,'2':4,'3':36},100)['category_correct']
    assert not s({'1':10,'3':90},100)['category_correct']
    assert s({'1':50,'2':50},100)['status']=='category_tie'
    assert s({'-1':100},100)['status']=='no_semantic_match'
    assert s({},0)['status']=='empty'
    a=s({'1':1,'-1':99},100);assert a['category_correct'] and a['semantic_match_fraction']==.01
    assert not s({'4':100},100)['category_correct']
    assert s({'4':100},100,'chair')['category_correct'] and not s({'4':100},100,'chair')['eligible_instance_correct']
    try:s({'99':1},1);raise AssertionError('missing ID must fail')
    except AssertionError as e:assert 'unmapped' in str(e)
    return dict(passed=True,checks=9)
def project(p,pose,depth):
    h,w=depth.shape;c=(p-pose[:3,3])@pose[:3,:3];z=-c[:,2];f=w/2/np.tan(np.radians(42)/2)
    u=f*c[:,0]/np.maximum(z,1e-9)+w/2-.5;v=-f*c[:,1]/np.maximum(z,1e-9)+h/2-.5
    ok=(z>.03)&(u>=0)&(u<w)&(v>=0)&(v<h);u=u[ok];v=v[ok];z=z[ok]
    iu=np.rint(u).astype(int).clip(0,w-1);iv=np.rint(v).astype(int).clip(0,h-1);vis=np.abs(z-depth[iv,iu])<=.1
    return u[vis],v[vis]
def scene_vertices(scene,M):
    p=next(ASSETS.glob('*/'+scene+'.semantic.glb'));j,b=M.glb(p);out=[];axis=np.array([[1,0,0],[0,0,1],[0,-1,0]])
    for mi,t in M.transforms(j):
        for prim in j['meshes'][mi]['primitives']:
            q=M.accessor(j,b,prim['attributes']['POSITION']).astype(float)
            ix=np.unique(M.accessor(j,b,prim['indices'],False).ravel()) if 'indices' in prim else np.arange(len(q))
            q=q[ix];out.append((q@t[:3,:3].T+t[:3,3])@axis.T)
    q=np.concatenate(out);return q[np.linspace(0,len(q)-1,min(35000,len(q)),dtype=int)]
def render_card(card,m,source,context):
    assert sha(m['points_path'])==m['points_sha256']
    with np.load(m['points_path']) as z:p=z['native_world' if source=='native' else 'selected_world'].copy()
    frames=[json.loads(x) for x in Path(m['observed_frame_manifest']).read_text().splitlines()][:m['observed_frame_count']]
    picks=[]
    for f in frames:
        fake=np.ones(f['depth_shape']);pose=np.asarray(f['sensor_pose_c2w']).reshape(4,4)
        # Cheap FOV test before reading a stored image; empty prediction keeps earliest real views.
        if len(p):
            c=(p-pose[:3,3])@pose[:3,:3]
            if not np.any(c[:,2]<-.03):continue
        fp=Path(m['observed_frame_manifest']).parent.parent/'observed_frames'/m['identity']/f['file']
        with np.load(fp) as z:depth=z['depth'];pose=z['sensor_pose_c2w'];u,v=project(p,pose,depth)
        picks.append((len(u),-int(f['seq']),f,fp))
    if not picks:
        for f in frames[:2]:
            fp=Path(m['observed_frame_manifest']).parent.parent/'observed_frames'/m['identity']/f['file'];picks.append((0,-int(f['seq']),f,fp))
    picks.sort(key=lambda x:(-x[0],-x[1]));chosen=picks[:2];assert chosen
    if len(chosen)==1:chosen=chosen*2
    fig=plt.figure(figsize=(13,9),dpi=100);manifest=[]
    for k,(_,_,f,fp) in enumerate(chosen):
        assert sha(fp)==f['file_sha256']
        with np.load(fp) as z:rgb=z['rgb'].copy();depth=z['depth'];pose=z['sensor_pose_c2w']
        if rgb.dtype!=np.uint8:assert 0<=rgb.min() and rgb.max()<=1;rgb=np.rint(rgb*255).astype(np.uint8)
        rgb=rgb[:,:,:3];u,v=project(p,pose,depth)
        for col in (0,1):
            ax=fig.add_subplot(2,3,k*3+col+1);ax.imshow(rgb);ax.axis('off');ax.set_title('原始RGB' if col==0 else '实际选中点投影（仅可见部分）',fontproperties=FP)
            if col:ax.scatter(u,v,s=2,c='#2469A0',alpha=.55)
        manifest.append(dict(seq=f['seq'],sha256=f['file_sha256'],visible_point_count=len(u)))
    ax=fig.add_subplot(1,3,3,projection='3d')
    display=p[np.linspace(0,len(p)-1,min(18000,len(p)),dtype=int)] if len(p) else p
    ax.scatter(context[:,0],context[:,2],context[:,1],s=1,c='#999999',alpha=.12,label='真实场景背景')
    if len(p):
        ax.scatter(display[:,0],display[:,2],display[:,1],s=3,c='#2469A0',alpha=.6,label='实际选中点')
        loc=np.median(p,axis=0);ax.scatter(*loc[[0,2,1]],s=110,c='#D44732',marker='*',label='评测定位点')
        lo=np.minimum(p.min(0),loc)-.4;hi=np.maximum(p.max(0),loc)+.4
        ax.set_xlim(lo[0],hi[0]);ax.set_ylim(lo[2],hi[2]);ax.set_zlim(lo[1],hi[1]);ax.set_box_aspect((hi-lo)[[0,2,1]])
    ax.view_init(25,-55);ax.set_xlabel('X (m)');ax.set_ylabel('Z (m)');ax.set_zlabel('高度 (m)');ax.legend(prop=FP,loc='lower left');ax.set_title('真实背景与实际点簇',fontproperties=FP)
    fig.suptitle('核验卡 '+card['card_id']+' ｜ 要找：'+ZH[card['target_category']],fontproperties=FP,fontsize=17)
    fig.text(.03,.025,'只判断整体指向的物体，不要求轮廓完美；看不清或混杂请填无法确定。蓝点投影受遮挡/重建误差影响，完整点簇见右图。',fontproperties=FP,fontsize=10)
    fig.tight_layout(rect=[0,.06,1,.94]);fig.savefig(O/'cards'/f"{card['card_id']}.jpg",pil_kwargs={'quality':85});plt.close(fig)
    return dict(frames=manifest,n=len(p),point_sha256=m['points_sha256'])
def main():
    assert not O.exists();O.mkdir(parents=True);save(O/'status.json',dict(stage='preparing',start=time.time()))
    save(O/'freeze.json',dict(code_sha256=sha(__file__),plan_sha256=sha(PLAN),plan_file=str(PLAN),data_root=str(D),selection=str(SEL),selection_sha256=sha(SEL),bootstrap=CB.DESCRIPTION,human_review_cards='not generated (EXT360)',tests=tests(),post_hoc_exploratory=True,changes_weights=False,changes_selection=False))
    source=S/'all_state_scores.jsonl';allrows=[json.loads(x) for x in source.read_text().splitlines()];ends=[x for x in allrows if x['last_natural_decision']]
    selection=json.loads(SEL.read_text())['episodes'];ids=[x['identity_sha256'] for x in selection];assert len(ids)==EXPECT and len(set(ids))==EXPECT
    scene_of={x['identity_sha256']:x['scene_id'] for x in selection};sc=[scene_of[i] for i in ids]
    assert len(ends)==2*EXPECT and len({(x['arm'],x['identity']) for x in ends})==2*EXPECT
    scenes=sorted({x['scene'] for x in ends});assert len(scenes)==NSCENES
    ann,official,mapping,conflicts,hashes=taxonomy(scenes);save(O/'taxonomy.json',dict(raw_to_task_category=mapping,conflicts=conflicts,source_sha256=hashes))
    records={}
    for arm in ('E1','e1p1'):
        for f in (D/ARMDIR[arm]/'runs').glob('*/understanding/active_decisions.jsonl'):
            done=CB.validated_complete_ids(f.parent.parent)
            for line in f.open():
                if not line.endswith('\n'):continue
                r=json.loads(line)
                if r['identity'] not in done:continue
                key=(arm,r['identity'],r['decision']);assert key not in records;records[key]=r
    results=[];by={}
    for r in ends:
        eligible={i for i,cs in official[r['scene']].items() if r['category'] in cs}
        m=records[r['arm'],r['identity'],r['decision']];assert m['points_sha256']==r['source_points_sha256']
        row=dict(arm=r['arm'],identity=r['identity'],scene=r['scene'],category=r['category'],decision=r['decision'],point_selected=r['point_selected'],radii={})
        for radius in ('0.05','0.1','0.15'):
            row['radii'][radius]={name:score_counts(r['metrics'][radius][name]['counts'],r['metrics'][radius][name]['prediction_n'],ann[r['scene']],mapping,r['category'],eligible,set(r['observed_instances'])) for name in ('native','deployed')}
            if not r['point_selected']:assert row['radii'][radius]['native']==row['radii'][radius]['deployed']
        results.append(row);by[r['arm'],r['identity']]=row
    summary=dict(scenes=len(scenes),episodes=2*EXPECT,episodes_per_arm=EXPECT,episodes_per_scene=CB.per_scene_counts(sc),bootstrap=CB.DESCRIPTION,human_primary_status='not_generated_in_ext360',automatic_is_geometry_dependent_proxy=True,main_radius=.1,radii={},same_state={})
    keys=('category_correct','majority_supported_correct','eligible_instance_correct','semantic_match_fraction','unmatched_fraction','target_share_of_all_points')
    for radius in ('0.05','0.1','0.15'):
        summary['radii'][radius]={k:compare([by['E1',i]['radii'][radius]['deployed'][k] for i in ids],[by['e1p1',i]['radii'][radius]['deployed'][k] for i in ids],sc) for k in keys}
        summary['same_state'][radius]={k:compare([by['e1p1',i]['radii'][radius]['native'][k] for i in ids],[by['e1p1',i]['radii'][radius]['deployed'][k] for i in ids],sc) for k in keys}
    cats=sorted({by['E1',i]['category'] for i in ids})
    summary['by_category_0.1_category_correct']={c:dict(n=sum(by['E1',i]['category']==c for i in ids),baseline=sum(by['E1',i]['radii']['0.1']['deployed']['category_correct'] for i in ids if by['E1',i]['category']==c),point=sum(by['e1p1',i]['radii']['0.1']['deployed']['category_correct'] for i in ids if by['E1',i]['category']==c)) for c in cats}
    save(O/'per_episode.json',results);save(O/'summary.json',summary)
    # Independent recomputation via instance-ID/category-membership sets, not score_counts.
    check=[]
    for r,out in zip(ends,results):
        for name in ('native','deployed'):
            c={int(k):v for k,v in r['metrics']['0.1'][name]['counts'].items() if int(k)>0}
            categories=set(mapping.get(ann[r['scene']][i],ann[r['scene']][i]) for i in c)
            totals={label:sum(v for i,v in c.items() if mapping.get(ann[r['scene']][i],ann[r['scene']][i])==label) for label in categories}
            winners=[k for k,v in totals.items() if v==max(totals.values())] if totals else []
            expected=len(winners)==1 and winners[0]==r['category'];assert expected==out['radii']['0.1'][name]['category_correct'];check.append(expected)
    save(O/'independent_audit.json',dict(passed=True,checks=len(check),source_sha256=sha(source),scene_count=len(scenes),episode_count=2*EXPECT,main_scores_recomputed=True))
    save(O/'status.json',dict(stage='complete_automatic_metrics_no_cards',scenes=len(scenes),episodes=2*EXPECT,cards=0))
    print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__':
    import argparse;ap=argparse.ArgumentParser()
    ap.add_argument('--data-root',type=Path,default=H);ap.add_argument('--selection',type=Path,default=H/'selection360.json')
    ap.add_argument('--summary',type=Path,default=H/'summary_r1');ap.add_argument('--out',type=Path,default=H)
    ap.add_argument('--expect',type=int,default=360);ap.add_argument('--scenes',type=int,default=36);ap.add_argument('--arm-prefix',default='');a=ap.parse_args()
    D,SEL,S,EXPECT,NSCENES=a.data_root.resolve(),a.selection.resolve(),a.summary.resolve(),a.expect,a.scenes;O=a.out.resolve()/'object_choice_review_r2'
    ARMDIR={k:a.arm_prefix+k for k in ('E1','e1p1')};assert H in O.parents,('outputs only inside this package',O)
    main()
