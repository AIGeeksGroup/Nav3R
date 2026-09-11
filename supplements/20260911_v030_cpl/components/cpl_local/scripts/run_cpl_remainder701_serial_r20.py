"""Restore previously validated single-Habitat execution after r19 exit134."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time
from run_cpl_remainder701_parallel_r19 import ROOT,CPL,OUT,HP,SELECTION,RESUME,identity,missing,stamp,write_json

JOURNAL=OUT/'scheduling_transition_r20.json'


def run():
    lock=(OUT/'r20_serial.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    j=json.loads(JOURNAL.read_text())
    s={'pid':os.getpid(),'status':'waiting_inflight_correct_shard5','updated_at':stamp(),'completed_jobs':[]}
    def save():
        s['updated_at']=stamp();write_json(OUT/'queue_status_r20_serial.json',s)
    save()
    try:
        child=j['preserved_child']
        while True:
            q=identity(child['pid'])
            if not q or q['state']=='Z' or q['start_ticks']!=child['start_ticks']:break
            time.sleep(60)
        assert (OUT/'resume/correct_remainder701_pair45_shard5_r18fallback67_complete.txt').exists()
        assert missing('correct','439-526')==''
        jobs=[('baseline','439-526','remainder701_pair45_shard5_r20serial56',20),
              ('correct','614-700','remainder701_pair45_shard7_r20serial56',16),
              ('baseline','614-700','remainder701_pair45_shard7_r20serial56',20)]
        for condition,indices,tag,attempts in jobs:
            # One renderer at a time, not merely sufficient VRAM.
            live=subprocess.check_output(['ps','-eo','args'],text=True).splitlines()
            assert not any(str(CPL/'code/scripts/run_mtu3d_objectnav_ab.py') in x and str(OUT) in x for x in live)
            raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True)
            free={int(x.split(',')[0]):int(x.split(',')[1]) for x in raw.strip().splitlines()}
            assert free[5]>=24000 and free[6]>=4000
            s.update(status='running',condition=condition,indices=indices,worker_gpu=5,renderer_gpu=6,attempts_remaining=attempts);save()
            rc=subprocess.call(['bash',str(RESUME),str(SELECTION),str(OUT),condition,'5','6',indices,tag,str(attempts)])
            s['exit_code']=rc;save()
            assert rc==0 and missing(condition,indices)==''
            s['completed_jobs'].append({'condition':condition,'indices':indices,'completed_at':stamp()});save()
        assert missing('correct','0-700')=='' and missing('baseline','0-700')==''
        s.update(status='complete',completed_at=stamp());save()
    except BaseException as e:
        s.update(status='failed',error=repr(e));save();raise


def handoff():
    assert not JOURNAL.exists(), 'Read existing journal; never relaunch automatically'
    waiting=identity(3029464)
    assert waiting and 'run_cpl_remainder701_parallel_r19.py remaining5' in waiting['cmd']
    assert Path('/proc/3029464/task/3029464/children').read_text().strip()==''
    assert json.loads((OUT/'queue_status_r19_remaining5.json').read_text())['status']=='waiting_inflight_correct_shard5'
    contained=json.loads((OUT/'r19_shard7_containment.json').read_text())
    for previous in contained['only_stopped_subtree']:
        q=identity(previous['pid'])
        assert not q or q['state']=='Z' or q['start_ticks']!=previous['start_ticks']
    child=identity(1684660)
    assert child and f'{RESUME} {SELECTION} {OUT} correct 6 7 439-526' in child['cmd']
    j={'created_at':stamp(),'reason':'Single-Habitat rollback after repeated exit134 in r19; all results/logs retained',
       'preserved_child':child,'stopped_waiter':waiting,'r19_shard7_all_processes_gone_verified':True,
       'correct_shard7_consumed_attempts':4,'correct_shard7_remaining_attempts':16}
    with JOURNAL.open('x') as f:json.dump(j,f,indent=2)
    os.kill(3029464,signal.SIGTERM)
    with (OUT/'logs/formal_remainder701_serial_r20.log').open('x') as f:
        p=subprocess.Popen([str(HP),str(Path(__file__).resolve()),'run'],stdin=subprocess.DEVNULL,
            stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    j.update(controller_pid=p.pid,state='launched');write_json(JOURNAL,j)
    (CPL/'logs/formal_remainder701_serial_r20.pid').write_text(str(p.pid)+'\n')
    print(json.dumps({'controller_pid':p.pid,'preserved_resume':child['pid'],'state':'waiting_then_serial_GPU5_6'}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['handoff','run']);a=p.parse_args()
    handoff() if a.mode=='handoff' else run()
