"""Only two queues on user-authorized GPU0/1, smoke separate from first4 formal."""
import argparse,concurrent.futures,hashlib,json,os,subprocess,time,traceback
from pathlib import Path
R=Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime')
N=R/'publication/physbench_understanding_long_history_v2_20260915_r1'
PY=R/'physbench_envs/envs/physbench-objectnav-habitat39/bin/python'
def save(p,j):
    with p.open('x') as f:json.dump(j,f,indent=2)
def verify():
    pre=json.loads((N/'preregistration.json').read_text())
    for rel,sha in pre['source_sha256'].items():assert hashlib.sha256((N/rel).read_bytes()).hexdigest()==sha,rel
    assert json.loads((N/'unit_tests.json').read_text())['exit_code']==0
    data=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True)
    free={int(l.split(',')[0]):int(l.split(',')[1]) for l in data.splitlines()}
    assert free[0]>40000 and free[1]>40000,free
    return free
def run(job):
    tag,ctl,gpu,render,kind=job
    indices='0,1' if kind=='smoke' else '0,1,2,3'
    status=dict(tag=tag,controller=ctl,gpu=gpu,render=render,kind=kind,started=time.time())
    env=dict(os.environ,NAV3R_UNDERSTANDING_DEADLINE=str(time.time()+(3600 if kind=='smoke' else 8*3600)))
    with (N/(tag+'.log')).open('x') as log:
        command=['bash',str(N/'source/launch.sh'),tag,str(gpu),str(render),indices,ctl,kind]
        proc=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        save(N/(tag+'_launch.json'),dict(pid=proc.pid,command=command,started=time.time()))
        status['navigation_exit']=proc.wait()
    if status['navigation_exit']==0:
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(render),MAGNUM_LOG='quiet',HABITAT_SIM_LOG='quiet',OPENBLAS_NUM_THREADS='2')
        with (N/(tag+'_semantic.log')).open('x') as log:
            proc=subprocess.Popen([str(PY),str(N/'source/evaluate_long_history.py'),str(N/'runs'/tag)],env=env,stdout=log,stderr=subprocess.STDOUT)
            status['semantic_pid']=proc.pid;status['semantic_exit']=proc.wait()
    status['finished']=time.time();save(N/(tag+'_completion.json'),status)
    return status
def audit_smoke(status):
    from long_history_support import select_rows
    assert all(s.get('navigation_exit')==0 and s.get('semantic_exit')==0 for s in status),status
    checks=[]
    for s in status:
        d=N/'runs'/s['tag'];ia=json.loads((d/'interface_audit.json').read_text());assert ia['passed'],ia
        records=[json.loads(l) for p in (d/'rollout').glob('records*.jsonl') for l in p.open()]
        rows=[json.loads(l) for l in (d/'rollout/paired_evaluation.jsonl').open()]
        assert len(records)==2
        for rec in records:
            assert rec['steps']==64 or rec['stop_called']
            assert rec['initial_scan_steps']==12
            rr=[x for x in rows if x['pair']['episode_identity_sha256']==rec['identity_sha256']]
            assert len(rr)==rec['decision_count'],(len(rr),rec['decision_count'])
            for row in rr:
                k=row['long_history'];assert k['action_count']<64 and k['initial_scan_actions']==12
                assert row['pair']['rollout_controller']==s['controller']
                assert row['pair']['same_state'] and not row['pair']['teacher_used_by_model']
        sensor=json.loads((d/'semantic_evaluation/sensor_audits.json').read_text())
        assert sensor and min(x['depth_fraction_within_1mm'] for x in sensor)>=.999
        scored=[json.loads(p.read_text()) for p in (d/'semantic_evaluation').glob('*.json') if p.name not in ['sensor_audits.json','evaluation_complete.json']]
        checks.append(dict(tag=s['tag'],completed_routes=len(records),decision_states=len(rows),sampled_states=len(select_rows(rows)),
            same_state_pair=True,interface=ia,semantic_replayed_frames=len(sensor),
            descriptive_scores={arm:dict(correct=sum(int(x['arms'][arm]['observed_target_grounding_correct']) for x in scored),n=len(scored)) for arm in ['baseline','correct_deployed','correct_raw_v182']}))
    save(N/'smoke_audit.json',dict(passed=True,checks=checks,performance_not_used_for_gate=True,late_phase_tested=False,
        scope='64-action engineering smoke only; not formal500 and not evidence of late gain',finished=time.time()))
def main(kind,revision):
    free=verify();save(N/(kind+'_'+revision+'_controller_started.json'),dict(pid=os.getpid(),started=time.time(),free_mib=free))
    jobs=[(kind+'_'+revision+'_baseline','baseline',0,1,kind),(kind+'_'+revision+'_correct','correct',1,0,kind)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:statuses=list(pool.map(run,jobs))
    save(N/(kind+'_'+revision+'_controller_completion.json'),statuses)
    if kind=='smoke':audit_smoke(statuses)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('kind',choices=['smoke','formal']);p.add_argument('--revision',default='r1');a=p.parse_args()
    try:main(a.kind,a.revision)
    except Exception:
        save(N/('failure_'+str(int(time.time()))+'.json'),dict(error=traceback.format_exc()));raise
