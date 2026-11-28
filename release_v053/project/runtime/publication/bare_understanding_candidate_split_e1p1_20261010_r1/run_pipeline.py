"""Isolated two-phase smoke/full controller; no GT-derived parameter selection."""
import argparse,hashlib,json,os,subprocess,sys,time,traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent;PUB=HERE.parent
OLD=PUB/'bare_understanding_iou_e1p1_20261009_r1'
PAIR=PUB/'bare_understanding_aabb_fix_e1p1_20261009_r1/paired_scoring_r2'
SRC=PUB/'bare_redo_und_readout_20261007_r1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
def write_new(p,x):
    with p.open('x') as f:json.dump(x,f,indent=2)
def validate(out,ids,full):
    rr=rows(out/'rows_shard00.jsonl');ee=[r for r in rr if r.get('kind')=='episode']
    assert len(ee)==len(ids) and {r['identity'] for r in ee}==set(ids)
    for e in ee:
        assert e['m0_ok'] and not e['error'] and not e['invalid'] and not e['gt_problems'] and not e['highres_mismatch'] and e['rolled_back_merges']==0,e
    side=rows(out/'deployment_shard00.jsonl');by={(r['identity'],r['decision']):r for r in side}
    assert len(by)==len(side)
    old={(r['identity'],r['decision']):r for r in rows(OLD/'replay_full_r1/deployment_shard00.jsonl')}
    keys=['native_query_locs_mtu3d','native_real_obj_mask','native_ground_logits','native_decision_logits']
    for k,r in by.items():
        assert r['same_input_legacy_equal'] and all(r[x]==old[k][x] for x in keys),k
    panel=[r for r in json.loads((HERE/'panel.json').read_text()) if r['identity'] in ids]
    assert all((p['identity'],p['decision']) in by for p in panel),'panel sidecar missing; do not exclude'
    if full:assert len(panel)==1010 and len(ee)==180
    return dict(passed=True,episodes=len(ee),decisions=len(side),panel=len(panel),native_bitwise_equal=True,same_input_legacy_equal=True,
                no_sample_exclusions=True,children=sum(r['deployment_audit']['n_children'] for r in side))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=['smoke','full'],required=True);a=ap.parse_args()
    status_path=HERE/f'{a.phase}_status.json';assert not status_path.exists(),'do not repeat controller'
    status=dict(stage='initializing',pid=os.getpid(),phase=a.phase,started=time.time())
    def save():status_path.write_text(json.dumps(status,indent=2))
    save()
    try:
        for name,target in [('panel.json',OLD/'panel.json'),('gt_boxes_glb_v3',OLD/'gt_boxes_glb_v3'),('metrics_v1.py',OLD/'metrics_v1.py'),('PREREG_METRICS_ZH.md',OLD/'PREREG_METRICS_ZH.md')]:
            p=HERE/name
            if not p.exists():p.symlink_to(target,target_is_directory=target.is_dir())
            assert p.resolve()==target.resolve()
        panel=json.loads((HERE/'panel.json').read_text());allids=sorted({p['identity'] for p in panel});assert len(allids)==180
        if a.phase=='smoke':
            from geometry_split import tests,RULES
            checks=tests()
            excluded={'930fb95317779c58e229762b1d70849f669575dbfa716b21b896c2008cd60a1d','9ad24a7b0fce1087efc3e195bcab673c9088d4bea1eed48a58a8a1d302a144d1','811c23d267ba16cd5e575f1eca37533c3dfa848e8782be7bccfac045ab78474b'}
            ids=[min(p['identity'] for p in panel if p['category']==c and p['identity'] not in excluded) for c in ['chair','bed','sofa']]
            codes={p.name:sha(p) for p in HERE.glob('*.py')}
            write_new(HERE/'same_run_freeze.json',dict(code_sha256=codes,panel_sha256=sha(HERE/'panel.json'),scorer_source_sha256=sha(PAIR/'score_same_run_v2.py'),rules=RULES,
                components_sha256=sha(SRC/'components.json'),plan_sha256=sha(HERE/'EXPERIMENT_PLAN_ZH.md'),tests=checks,smoke_ids=ids,selection='lexicographic identity per chair/bed/sofa; excludes illustrative cases; no GT scores'))
        else:
            assert json.loads((HERE/'smoke_validation.json').read_text())['passed']
            ids=allids
        freeze=json.loads((HERE/'same_run_freeze.json').read_text())
        for n,s in freeze['code_sha256'].items():assert sha(HERE/n)==s,n
        assert sha(SRC/'components.json')==freeze['components_sha256']
        free=int(subprocess.check_output(['nvidia-smi','--id=5','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
        assert free>=4200,free
        out=HERE/('replay_smoke' if a.phase=='smoke' else 'replay_full_r1');assert not out.exists()
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='5',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
        cmd=[sys.executable,'-B',str(HERE/'replay_split.py'),'--components',str(SRC/'components.json'),'--out',str(out),'--episodes',','.join(ids)]
        with (HERE/f'{a.phase}_replay.log').open('x') as log:
            p=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
            status.update(stage=f'{a.phase}_replay_running',child_pid=p.pid,episodes=len(ids),gpu=5);save();rc=p.wait()
        assert rc==0,f'replay exit {rc}'
        validation=validate(out,ids,a.phase=='full');write_new(HERE/('smoke_validation.json' if a.phase=='smoke' else 'same_run_validation.json'),validation)
        if a.phase=='full':
            for arm in ['legacy','split']:
                status.update(stage='cpu_scoring',arm=arm);save()
                with (HERE/f'scoring_{arm}.log').open('x') as log:
                    subprocess.run([sys.executable,'-B',str(HERE/'score_split.py'),'--arm',arm],stdout=log,stderr=subprocess.STDOUT,check=True)
        status.update(stage='smoke_passed_ready_full' if a.phase=='smoke' else 'complete_ready_report',validation=validation,finished=time.time());save()
    except Exception:
        status.update(stage='blocked_pipeline',error=traceback.format_exc(),finished=time.time());save();raise
if __name__=='__main__':main()
