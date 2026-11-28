"""Wait for all captured routes, then independent GT replay on allowed Habitat GPUs."""
import hashlib,json,os,subprocess,sys,time
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parent.parent
PY=R/'physbench_envs/envs/physbench-objectnav-habitat39/bin/python'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,j):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(j,indent=2));os.replace(t,p)
def run():
    launch=H/'scoring_launch.json';assert not launch.exists()
    save(launch,dict(pid=os.getpid(),created=time.time(),gpu=[4,6,7],eta_after_routes_minutes=[30,90]))
    assert json.loads(subprocess.check_output([str(PY),str(H/'score_active.py'),'tests'],text=True))['passed']
    freeze=dict(code_sha256={f:sha(H/f) for f in ['score_active.py','score_controller.py']},
        protocol_sha256=sha(H/'EXPERIMENT_PLAN_ZH.md'),selection_sha256=sha(H/'selection36.json'),created=time.time())
    save(H/'scoring_freeze.json',freeze)
    while True:
        state=json.loads((H/'status.json').read_text())
        if state['stage']=='blocked':raise RuntimeError('route controller blocked; no scoring')
        if state['stage']=='routes_complete_ready_semantic_scoring':break
        save(H/'scoring_status.json',dict(stage='waiting_for_routes',updated=time.time()))
        time.sleep(60)
    for f,h in freeze['code_sha256'].items():assert sha(H/f)==h
    assert sha(H/'EXPERIMENT_PLAN_ZH.md')==freeze['protocol_sha256']
    pending=sorted(p.parent for arm in ('E1','e1p1') for p in (H/arm/'runs').glob('*/capture_validation.json'))
    assert len(pending)==26 # 2 pilots + 12 three-episode chunks per arm (last chunk two)
    active=[];done=[]
    while pending or active:
        for j in list(active):
            rc=j['proc'].poll()
            if rc is None:continue
            j['log'].close();active.remove(j);assert rc==0,('semantic scoring failure',str(j['run']),rc)
            assert (j['run']/'semantic_scores_r1/complete.json').is_file();done.append(j['run'])
        free={int(a):int(b) for a,b in (l.split(',') for l in subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True).strip().splitlines())}
        for g in (4,6,7):
            if pending and not any(j['gpu']==g for j in active) and free[g]>=4096:
                r=pending.pop(0);log=(r/'semantic_scoring_r1.log').open('x')
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(g),PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
                p=subprocess.Popen([str(PY),str(H/'score_active.py'),'run','--run',str(r),'--gpu',str(g)],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                active.append(dict(proc=p,log=log,run=r,gpu=g))
        save(H/'scoring_status.json',dict(stage='semantic_scoring',completed_chunks=len(done),pending=len(pending),
            active=[dict(pid=j['proc'].pid,gpu=j['gpu'],run=str(j['run'])) for j in active],updated=time.time()))
        if pending or active:time.sleep(30)
    with (H/'aggregate_r1.log').open('x') as f:
        subprocess.run([str(PY),str(H/'score_active.py'),'aggregate'],check=True,stdout=f,stderr=subprocess.STDOUT)
    save(H/'scoring_status.json',dict(stage='complete_ready_report',episodes=72,scenes=36,updated=time.time()))
if __name__=='__main__':
    try:run()
    except Exception as e:
        save(H/'scoring_status.json',dict(stage='blocked',error=repr(e),updated=time.time()));raise
