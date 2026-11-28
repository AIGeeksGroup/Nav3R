"""Wait for all captured routes, then independent GT replay on allowed Habitat GPUs."""
import hashlib,json,os,subprocess,sys,time
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parent.parent
PY=R/'physbench_envs/envs/physbench-objectnav-habitat39/bin/python'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,j):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(j,indent=2));os.replace(t,p)
# ---- EXT360 patched copy: no hard-coded shard count, validated shards only, configurable scorers per GPU, a failure stops
# new launches but running scorers are supervised to the end, then the automatic chain (aggregate -> object choice ->
# identity -> independent bootstrap audit; no human-review cards) ----
WRK=R/'physbench_envs/envs/physbench-objectnav-mtu3d/bin/python'
sys.path.insert(0,str(H));import ext360_common as CB
GPUS=(4,6,7);SCORE_MIB=4096
CODE=['score_active.py','score_controller.py','ext360_common.py','object_choice_review_r2.py','score_identity_r1.py','test_metric_revision_r2.py']
def gpu_free():
    return {int(a):int(b) for a,b in (l.split(',') for l in subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True).strip().splitlines())}
def run(per_gpu=2):
    assert 1<=per_gpu<=4
    launch=H/'scoring_launch.json';assert not launch.exists()
    save(launch,dict(pid=os.getpid(),created=time.time(),gpu=list(GPUS),per_gpu=per_gpu,min_free_mib=SCORE_MIB))
    assert json.loads(subprocess.check_output([str(PY),str(H/'score_active.py'),'tests'],text=True))['passed']
    freeze=dict(code_sha256={f:sha(H/f) for f in CODE},protocol_sha256=sha(H/'PREREG_ACTIVE_EXT360_ZH.md'),
        selection_sha256=sha(H/'selection360.json'),bootstrap=CB.DESCRIPTION,created=time.time())
    save(H/'scoring_freeze.json',freeze)
    while True:
        state=json.loads((H/'status.json').read_text())
        if state['stage'] in ('blocked','stopped'):raise RuntimeError('route controller '+state['stage']+'; no scoring')
        if state['stage']=='routes_complete_ready_semantic_scoring':break
        save(H/'scoring_status.json',dict(stage='waiting_for_routes',updated=time.time()))
        time.sleep(60)
    for f,h in freeze['code_sha256'].items():assert sha(H/f)==h
    assert sha(H/'PREREG_ACTIVE_EXT360_ZH.md')==freeze['protocol_sha256']
    eps=json.loads((H/'selection360.json').read_text())['episodes'];ids={e['identity_sha256'] for e in eps};assert len(ids)==len(eps)==360
    pending=[]
    for arm in ('E1','e1p1'):
        seen=set()
        for d in sorted(p for p in (H/arm/'runs').iterdir() if p.is_dir()):
            got=CB.validated_complete_ids(d)
            assert not (got&seen),('identity complete in two validated shards',str(d));seen|=got
            if got and not (d/'semantic_scores_r1/complete.json').exists():
                assert not (d/'semantic_scores_r1').exists(),('half-written semantic scores; inspect before re-scoring',str(d))
                pending.append(d)
        assert seen==ids,(arm,len(seen))
    active=[];done=[];failed=[];total=len(pending)
    while pending or active:
        for j in list(active):
            rc=j['proc'].poll()
            if rc is None:continue
            j['log'].close();active.remove(j)
            if rc!=0 or not (j['run']/'semantic_scores_r1/complete.json').is_file():failed.append(dict(run=str(j['run']),rc=rc))
            else:done.append(str(j['run']))
        if failed:pending=[]
        else:
            try:free=gpu_free()
            except Exception:free={}
            for g in GPUS:
                while pending and sum(j['gpu']==g for j in active)<per_gpu and free.get(g,0)>=SCORE_MIB:
                    r=pending.pop(0);log=(r/'semantic_scoring_r1.log').open('x')
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(g),PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
                    p=subprocess.Popen([str(PY),str(H/'score_active.py'),'run','--run',str(r),'--gpu',str(g)],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    active.append(dict(proc=p,log=log,run=r,gpu=g));free[g]=free.get(g,0)-SCORE_MIB
        save(H/'scoring_status.json',dict(stage='semantic_scoring',shards=total,completed_shards=len(done),pending=len(pending),failed=failed,
            active=[dict(pid=j['proc'].pid,gpu=j['gpu'],run=str(j['run'])) for j in active],updated=time.time()))
        if pending or active:time.sleep(30)
    if failed:raise RuntimeError(('semantic scoring failures',failed))
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
    for name,cmd in [('aggregate_ext360.log',[str(PY),str(H/'score_active.py'),'aggregate']),
                     ('object_choice_ext360.log',[str(WRK),str(H/'object_choice_review_r2.py')]),
                     ('identity_ext360.log',[str(WRK),str(H/'score_identity_r1.py')]),
                     ('bootstrap_audit_ext360.log',[str(WRK),str(H/'test_metric_revision_r2.py')])]:
        save(H/'scoring_status.json',dict(stage='running_'+name[:-4],updated=time.time()))
        with (H/name).open('x') as f:subprocess.run(cmd,check=True,stdout=f,stderr=subprocess.STDOUT,cwd=H,env=env)
    save(H/'scoring_status.json',dict(stage='complete_ready_report',episodes=720,scenes=36,updated=time.time()))
if __name__=='__main__':
    import argparse;ap=argparse.ArgumentParser();ap.add_argument('--per-gpu',type=int,default=2);a=ap.parse_args()
    try:run(a.per_gpu)
    except Exception as e:
        save(H/'scoring_status.json',dict(stage='blocked',error=repr(e),updated=time.time()));raise
