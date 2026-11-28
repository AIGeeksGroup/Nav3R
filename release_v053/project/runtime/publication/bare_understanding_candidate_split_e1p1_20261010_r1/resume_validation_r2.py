"""Repair validation semantics only: recorded rollbacks must be reproduced exactly."""
import hashlib,json,os,subprocess,sys,time,traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'bare_understanding_iou_e1p1_20261009_r1'
def rows(p):return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def new(p,x):
    with p.open('x') as f:json.dump(x,f,indent=2)
def main():
    status_path=HERE/'resume_status_r2.json';assert not status_path.exists()
    s=dict(stage='validation_r2',pid=os.getpid(),started=time.time())
    def save():status_path.write_text(json.dumps(s,indent=2))
    save()
    try:
        freeze=json.loads((HERE/'same_run_freeze.json').read_text())
        for n,h in freeze['code_sha256'].items():assert hashlib.sha256((HERE/n).read_bytes()).hexdigest()==h,n
        rr=rows(HERE/'replay_full_r1/rows_shard00.jsonl');orig=rows(OLD/'replay_full_r1/rows_shard00.jsonl')
        ee=[r for r in rr if r.get('kind')=='episode'];oe={r['identity']:r for r in orig if r.get('kind')=='episode'}
        assert len(ee)==180 and len({r['identity'] for r in ee})==180 and {r['identity'] for r in ee}==set(oe)
        roll=[]
        for e in ee:
            assert e['m0_ok'] and not e['error'] and not e['invalid'] and not e['gt_problems'] and not e['highres_mismatch'] and not e['policy_dependent'],e
            expected=oe[e['identity']]['rolled_back_merges']
            assert e['rolled_back_merges']==expected,(e['identity'],expected,e['rolled_back_merges'])
            if expected:roll.append(dict(identity=e['identity'],recorded=expected,replayed=e['rolled_back_merges']))
        checked=0
        for r in rr:
            if 'm0_sha_ok' in r and r.get('inflow'):
                assert r['m0_sha_ok'] and r['m0_step_ok'] and r['m0_count_ok'],r
                checked+=1
        side=rows(HERE/'replay_full_r1/deployment_shard00.jsonl');by={(r['identity'],r['decision']):r for r in side};assert len(by)==len(side)
        ob={(r['identity'],r['decision']):r for r in rows(OLD/'replay_full_r1/deployment_shard00.jsonl')}
        keys=['native_query_locs_mtu3d','native_real_obj_mask','native_ground_logits','native_decision_logits']
        for k,r in by.items():
            assert r['same_input_legacy_equal'] and all(r[n]==ob[k][n] for n in keys),k
            for c in r['deployment_audit']['proposals']:
                assert c['confidence_recomputed'] and c['retained_fraction']>=.95 and c['n']>=30
        panel=json.loads((HERE/'panel.json').read_text());assert len(panel)==1010 and len({(p['identity'],p['decision']) for p in panel})==1010
        assert len({p['scene'] for p in panel})==36 and all((p['identity'],p['decision']) in by for p in panel)
        v=dict(passed=True,episodes=180,decisions=len(side),panel=1010,scenes=36,native_bitwise_equal=True,same_input_legacy_equal=True,
               no_sample_exclusions=True,recorded_rollbacks=roll,additional_rollbacks=0,decision_m0_checks=checked,
               validation_amendment='zero EXTRA rollback, not zero captured rollback; original failure preserved')
        new(HERE/'same_run_validation.json',v)
        new(HERE/'validation_amendment_r2.json',dict(reason='recorded transactions include four rolled-back merges; original R4 faithfully replays skips',
             validation=v,code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),model_data_thresholds_unchanged=True,
             original_status_sha256=hashlib.sha256((HERE/'full_status.json').read_bytes()).hexdigest()))
        for arm in ['legacy','split']:
            s.update(stage='cpu_scoring',arm=arm);save()
            with (HERE/f'scoring_{arm}_r2.log').open('x') as log:
                subprocess.run([sys.executable,'-B',str(HERE/'score_split.py'),'--arm',arm],stdout=log,stderr=subprocess.STDOUT,check=True)
        s.update(stage='complete_ready_report',finished=time.time());save()
    except Exception:
        s.update(stage='blocked_resume',error=traceback.format_exc(),finished=time.time());save();raise
if __name__=='__main__':main()
