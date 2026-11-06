"""EXT360 copy (2026-10-11) of the original 2026-10-11 actual-clusters package file run_pipeline.py; string patches listed in build/build_manifest_clusters.json.
GPU5 smoke then SHARDED full replay (one --out per shard, merged), internal validation, point-level scoring; frozen output dirs."""
import argparse,hashlib,json,os,subprocess,sys,time,traceback
from pathlib import Path
H=Path(__file__).resolve().parent;P=H.parent
sys.path.insert(0,str(H));import ext_common as EXT
SRC=P/'bare_redo_und_readout_20261007_r1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
def main():
    # EXT360: panel from the route itself (make_panel.py) -> GPU5 smoke (3 ids, 1 shard) -> SHARDED full replay (one --out per
    # shard, merged) -> internal validation (ext_common.validate_replay; replaces the old-sidecar checks) -> CPU scoring.
    ap=argparse.ArgumentParser();ap.add_argument('--route',required=True,choices=['ext360','smoke_old']);ap.add_argument('--prefix',default='')
    ap.add_argument('--nshards',type=int,default=8);ap.add_argument('--no-smoke',action='store_true');ap.add_argument('--smoke-only',action='store_true')
    ap.add_argument('--expect-scenes',type=int,default=EXT.N_SCENES);a=ap.parse_args();pre=a.prefix
    assert a.nshards>=1 and not (a.no_smoke and a.smoke_only)
    st=H/f'{pre}status.json';assert not st.exists();status=dict(stage='initializing',pid=os.getpid(),started=time.time(),route=a.route,prefix=pre,nshards=a.nshards)
    def save(): st.write_text(json.dumps(status,indent=2))
    save()
    try:
        route=EXT.use_route(a.route);panel_path=H/f'{pre}panel.json'
        with (H/f'{pre}make_panel.log').open('x') as f:subprocess.run([sys.executable,'-B',str(H/'make_panel.py'),'--route',a.route,'--out',str(panel_path)],stdout=f,stderr=subprocess.STDOUT,check=True)
        panel=json.loads(panel_path.read_text());allids=sorted({p['identity'] for p in panel});assert allids,'empty panel'
        assert len({p['scene'] for p in panel})==a.expect_scenes,('scene count',len({p['scene'] for p in panel}))
        meta=json.loads((H/f'{pre}panel_meta.json').read_text());status.update(panel=dict(states=len(panel),episodes=len(allids),missing=len(meta['missing_identities'])));save()
        smoke=sorted({min(p['identity'] for p in panel if p['category']==cat) for cat in ['chair','bed','sofa'] if any(p['category']==cat for p in panel)})
        pins={str(p):sha(p) for p in [*H.glob('*.py'),SRC/'components.json',SRC/'r4_proposal_replay_v1_1.py',SRC/'und_readout_common.py',SRC/'und_readout_common_v1_1.py',P/'bare_understanding_aabb_fix_e1p1_20261009_r1/cluster_diagnosis_r1/replay_clusters.py',P/'bare_understanding_point_overlap_20261011_r1/score_points.py',Path(route['selection'])]}
        with (H/f'{pre}freeze.json').open('x') as f:f.write(json.dumps(dict(pins=pins,panel_sha=sha(panel_path),panel_states=len(panel),panel_episodes=len(allids),route=route,smoke_ids=smoke,gpu=5,nshards=a.nshards),indent=2))
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='5',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
        phases=([] if a.no_smoke else [('smoke',smoke,1)])+([] if a.smoke_only else [('full',allids,a.nshards)])
        for phase,ids,nsh in phases:
            for p,h in pins.items():assert sha(Path(p))==h,('pinned file drifted',p)
            free=int(subprocess.check_output(['nvidia-smi','--id=5','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip());assert free>=4200*nsh,f'GPU5 free {free} MiB < {4200*nsh} MiB'
            base=H/f'{pre}replay_{phase}_r1';base.mkdir()
            kids=[]
            for k in range(nsh):
                cmd=[sys.executable,'-B',str(H/'replay_actual.py'),'--route',a.route,'--panel',str(panel_path),'--components',str(SRC/'components.json'),'--out',str(base/f'shard{k:02d}'),'--episodes',','.join(ids),'--shard',str(k),'--nshards',str(nsh)]
                f=(base/f'shard{k:02d}.log').open('x');kids.append((subprocess.Popen(cmd,env=env,stdout=f,stderr=subprocess.STDOUT),f))
            status.update(stage=f'{phase}_running',child_pids=[c.pid for c,_ in kids],episodes=len(ids),shards=nsh,gpu=5);save()
            rcs=[c.wait() for c,_ in kids]
            for _,f in kids:f.close()
            assert all(rc==0 for rc in rcs),f'{phase} replay failed: {rcs}'
            merge=EXT.merge_replay(base,nsh)
            validation=EXT.validate_replay(base/'merged',panel,ids,a.route)
            with (H/f'{pre}{phase}_validation.json').open('x') as f:f.write(json.dumps(dict(validation,merge=merge),indent=2))
            status.update(stage=f'{phase}_validated',validation=validation);save()
        if not a.smoke_only:
            status.update(stage='cpu_scoring');save()
            with (H/f'{pre}scoring.log').open('x') as f:subprocess.run([sys.executable,'-B',str(H/'score_actual.py'),'--route',a.route,'--panel',str(panel_path),'--replay',str(H/f'{pre}replay_full_r1/merged'),'--out',str(H/f'{pre}scores_actual_r1'),'--expect-scenes',str(a.expect_scenes)],stdout=f,stderr=subprocess.STDOUT,check=True)
        status.update(stage='smoke_validated' if a.smoke_only else 'complete_ready_report_visualization',finished=time.time());save()
    except Exception:
        status.update(stage='blocked',error=traceback.format_exc(),finished=time.time());save();raise
if __name__=='__main__':main()
