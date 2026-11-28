"""Single-GPU smoke then full replay and point-level scoring; frozen output dirs."""
import hashlib,json,os,subprocess,sys,time,traceback
from pathlib import Path
H=Path(__file__).resolve().parent;P=H.parent
S=P/'bare_understanding_aabb_fix_e1p1_20261009_r1/paired_scoring_r2'
SRC=P/'bare_redo_und_readout_20261007_r1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
def main():
    assert not (H/'status.json').exists();status=dict(stage='initializing',pid=os.getpid(),started=time.time())
    def save(): (H/'status.json').write_text(json.dumps(status,indent=2))
    save()
    try:
        for name,target in [('panel.json',S/'panel.json'),('old_deployment.jsonl',S/'replay_full_r1/deployment_shard00.jsonl')]:
            (H/name).symlink_to(target)
        panel=json.loads((H/'panel.json').read_text());allids=sorted({p['identity'] for p in panel});assert len(allids)==180
        smoke=sorted({min(p['identity'] for p in panel if p['category']==cat) for cat in ['chair','bed','sofa']});assert len(smoke)==3
        old={(r['identity'],r['decision']):r for r in rows(H/'old_deployment.jsonl')}
        oldmarkers={r['identity']:r for r in rows(S/'replay_full_r1/rows_shard00.jsonl') if r.get('kind')=='episode'}
        pins={str(p):sha(p) for p in [*H.glob('*.py'),H/'EXPERIMENT_PLAN_ZH.md',SRC/'components.json',SRC/'r4_proposal_replay_v1_1.py',P/'bare_understanding_aabb_fix_e1p1_20261009_r1/cluster_diagnosis_r1/replay_clusters.py',P/'bare_understanding_point_overlap_20261011_r1/score_points.py']}
        (H/'freeze.json').write_text(json.dumps(dict(pins=pins,panel_sha=sha(H/'panel.json'),old_sidecar_sha=sha(H/'old_deployment.jsonl'),smoke_ids=smoke,gpu=5),indent=2))
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='5',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
        for phase,ids in [('smoke',smoke),('full',allids)]:
            for p,h in pins.items():assert sha(Path(p))==h
            free=int(subprocess.check_output(['nvidia-smi','--id=5','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip());assert free>=4200
            out=H/f'replay_{phase}_r1';cmd=[sys.executable,'-B',str(H/'replay_actual.py'),'--components',str(SRC/'components.json'),'--out',str(out),'--episodes',','.join(ids)]
            with (H/f'{phase}.log').open('x') as f:
                child=subprocess.Popen(cmd,env=env,stdout=f,stderr=subprocess.STDOUT);status.update(stage=f'{phase}_running',child_pid=child.pid,episodes=len(ids),gpu=5);save();rc=child.wait()
            assert rc==0,f'{phase} replay failed: {rc}'
            rr=rows(out/'rows_shard00.jsonl');ee=[r for r in rr if r.get('kind')=='episode'];assert len(ee)==len(ids) and {e['identity'] for e in ee}==set(ids)
            for e in ee:
                assert e['m0_ok'] and not e['error'] and not e['invalid'] and not e['gt_problems'] and not e['highres_mismatch'],e
                assert e['rolled_back_merges']==oldmarkers[e['identity']]['rolled_back_merges'],'new replay rollback difference'
            side=rows(out/'deployment.jsonl');by={(r['identity'],r['decision']):r for r in side};assert len(by)==len(side)
            for k,r in by.items():
                assert r['same_input_equal']
                if k in old:
                    for key in ['native_query_locs_mtu3d','native_real_obj_mask','native_ground_logits','native_decision_logits']:assert r[key]==old[k][key],(k,key)
            slots=[p for p in panel if p['identity'] in ids]
            for p in slots:
                k=p['identity'],p['decision']
                if k not in by:assert not old[k]['readout_point_selected'],'missing selected state'
                elif by[k]['point_selected']:assert Path(by[k]['cluster_path']).exists()
            validation=dict(passed=True,episodes=len(ee),states=len(slots),decisions=len(side),same_input_exact=True,native_exact=True,original_rollbacks_preserved=True,selection_differences=sum(by[k]['point_selected']!=old[k]['readout_point_selected'] for k in by if k in old))
            (H/f'{phase}_validation.json').write_text(json.dumps(validation,indent=2));status.update(stage=f'{phase}_validated',validation=validation);save()
        status.update(stage='cpu_scoring');save()
        with (H/'scoring.log').open('x') as f:subprocess.run([sys.executable,'-B',str(H/'score_actual.py'),'--replay',str(H/'replay_full_r1'),'--out',str(H/'scores_actual_r1')],stdout=f,stderr=subprocess.STDOUT,check=True)
        status.update(stage='complete_ready_report_visualization',finished=time.time());save()
    except Exception:
        status.update(stage='blocked',error=traceback.format_exc(),finished=time.time());save();raise
if __name__=='__main__':main()
