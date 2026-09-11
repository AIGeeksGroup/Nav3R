"""Scheduling-only handoff: preserve in-flight shard5, move unstarted shard7 to GPU5/7.

No inference code, model, outcome rule or episode membership is modified.
The old queue parent ONLY is terminated after exact /proc identity checks.
"""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814')
CPL = ROOT/'runtime/staging/objectnav_v187_v189_v191_cpl_20260901'
OUT = ROOT/'runtime/objectnav_hm3d_v2/v191_cpl_remainder701_val36_r1_20260905'
HP = ROOT/'runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python'
SELECTION = CPL/'selections/v191_cpl_remainder701.json'
RESUME = CPL/'scripts/run_cpl_condition_resume.sh'
JOURNAL = OUT/'scheduling_transition_r19.json'


def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def identity(pid):
    try:
        text = Path(f'/proc/{pid}/stat').read_text().split(') ', 1)[1].split()
        cmd = Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0', b' ').decode()
        return {'pid':pid, 'state':text[0], 'ppid':int(text[1]), 'start_ticks':text[19], 'cmd':cmd}
    except FileNotFoundError:
        return None


def missing(condition, indices):
    return subprocess.check_output([str(HP),str(CPL/'scripts/cpl_missing_indices.py'),
        '--selection',str(SELECTION),'--condition-root',str(OUT/condition),
        '--indices',indices],text=True).strip()


def write_json(path, value):
    path.write_text(json.dumps(value,indent=2),encoding='utf8')


def worker(mode):
    lock=(OUT/f'r19_{mode}.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    journal=json.loads(JOURNAL.read_text())
    state={'mode':mode,'pid':os.getpid(),'started_at':stamp(),'status':'starting'}
    status_path=OUT/f'queue_status_r19_{mode}.json'
    def save():
        state['updated_at']=stamp();write_json(status_path,state)
    save()
    try:
        if mode=='remaining5':
            child=journal['preserved_child']
            state['status']='waiting_inflight_correct_shard5';save()
            while True:
                current=identity(child['pid'])
                if current is None or current['state']=='Z' or current['start_ticks']!=child['start_ticks']:
                    break
                time.sleep(60)
            sentinel=OUT/'resume/correct_remainder701_pair45_shard5_r18fallback67_complete.txt'
            assert sentinel.exists(), 'In-flight resume ended without completion marker; inspect original logs'
            assert missing('correct','439-526')=='', 'In-flight correct shard5 incomplete; do not launch duplicates'
            state['inherited_correct_completed_at']=stamp();save()
            jobs=[('baseline','439-526',6,7,'remainder701_pair45_shard5_r19continue67')]
        else:
            assert mode=='shard7'
            jobs=[(x,'614-700',5,7,'remainder701_pair45_shard7_r19parallel57') for x in ['correct','baseline']]
        state['completed_jobs']=[]
        for condition,indices,gpu,render,tag in jobs:
            state.update(status='running',condition=condition,indices=indices,worker_gpu=gpu,renderer_gpu=render);save()
            print(json.dumps(state),flush=True)
            rc=subprocess.call(['bash',str(RESUME),str(SELECTION),str(OUT),condition,str(gpu),str(render),indices,tag,'20'])
            state['last_exit_code']=rc;save()
            assert rc==0, f'Resume exhausted or failed: {condition}, exit {rc}'
            assert missing(condition,indices)=='', 'Resume returned zero but identities missing'
            state['completed_jobs'].append({'condition':condition,'indices':indices,'completed_at':stamp()});save()
        state['status']='complete';save()
        print(json.dumps(state),flush=True)
    except BaseException as e:
        state.update(status='failed',error=repr(e));save()
        raise


def handoff():
    # Exclusive journal is also a retry guard: never kill/launch twice.
    assert not JOURNAL.exists(), 'Handoff already attempted; read journal instead of repeating'
    old_pid=2530294
    child_pid=1684660
    old=identity(old_pid);child=identity(child_pid)
    assert old and old['state']!='Z' and child and child['state']!='Z'
    assert old['cmd'].strip()==f'bash {CPL}/scripts/run_cpl_remainder701_pair45_fallback67_r18.sh'
    assert child['ppid']==old_pid and f'{RESUME} {SELECTION} {OUT} correct 6 7 439-526 remainder701_pair45_shard5_r18fallback67 20' in child['cmd']
    assert missing('correct','614-700')=='614-700'
    assert missing('baseline','614-700')=='614-700'
    gpu_rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True)
    free={int(x.split(',')[0]):int(x.split(',')[1]) for x in gpu_rows.strip().splitlines()}
    assert free[5]>=24000 and free[7]>=4000, f'Insufficient headroom: {free}'
    hash_paths=[SELECTION,RESUME,CPL/'scripts/run_cpl_condition_shard.sh',
        CPL/'code/scripts/run_objectnav_v26_eval_h100.sh',CPL/'code/scripts/run_mtu3d_objectnav_ab.py',
        CPL/'code/scripts/mtu3d_objectnav_worker.py',Path(__file__),
        CPL/'protocol/preregistration_amendment_r19_gpu5_parallel_shard7.json']
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in hash_paths}
    journal={'created_at':stamp(),'old_parent':old,'preserved_child':child,'free_memory_mib':free,
        'input_sha256':hashes,'untouched_shard7_verified_before_launch':True,'state':'prepared'}
    with JOURNAL.open('x') as f:json.dump(journal,f,indent=2)
    # SIGTERM to this bash PID only, never a process group or a descendant.
    os.kill(old_pid,signal.SIGTERM)
    for _ in range(30):
        current=identity(old_pid)
        if current is None or current['state']=='Z':break
        time.sleep(.1)
    else:raise RuntimeError('Old parent still alive: do not launch parallel work')
    current=identity(child_pid)
    assert current and current['start_ticks']==child['start_ticks'] and current['state']!='Z'
    journal.update(state='old_parent_stopped_child_preserved',transition_at=stamp());write_json(JOURNAL,journal)
    processes={}
    for mode in ['remaining5','shard7']:
        log=OUT/f'logs/formal_remainder701_{mode}_r19.log'
        with log.open('x') as f:
            p=subprocess.Popen([str(HP),str(Path(__file__).resolve()),mode],stdin=subprocess.DEVNULL,
                stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        processes[mode]=p.pid
        (CPL/f'logs/formal_remainder701_{mode}_r19.pid').write_text(str(p.pid)+'\n')
    journal.update(state='launched',new_controllers=processes,launched_at=stamp());write_json(JOURNAL,journal)
    print(json.dumps(journal,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['handoff','remaining5','shard7'])
    a=p.parse_args()
    handoff() if a.mode=='handoff' else worker(a.mode)
