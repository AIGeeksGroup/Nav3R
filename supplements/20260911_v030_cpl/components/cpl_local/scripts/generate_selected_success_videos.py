"""Bounded showcase generation. At most two geometry processes on GPU5.

Capture and rendering are separate stages; never overlap Habitat with geometry
processes. Existing science outputs and earlier demo outputs remain read-only.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import time


def main(a):
    spec=json.loads((a.output/'selection.json').read_text())
    chosen=[x for x in spec['ranked_candidates'] if x['ordinal'] in a.ordinals]
    assert len(chosen)==len(a.ordinals)
    env=os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='5',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',
        MAGNUM_LOG='quiet',HABITAT_SIM_LOG='quiet',HF_HUB_OFFLINE='1',
        PYTHONPATH=f'{a.cpl}/code:{a.root}/code',HF_HOME=f'{a.root}/runtime/physbench_envs/hf_home',
        TORCH_HOME=f'{a.root}/runtime/physbench_envs/torch_home')
    hp=str(a.root/'runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python')
    gp=str(a.root/'runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python')
    scripts=a.cpl/'scripts'
    results=[]
    for x in chosen:
        key=f"{x['category']}_{x['scene_id']}_{x['identity_sha256'][:10]}"
        parent=a.output/'cases'/key;parent.mkdir(parents=True,exist_ok=False)
        results.append({'selection':x,'directory':str(parent),'stage':'pending','passed':False})
    started=time.perf_counter()
    def save():
        state={'elapsed_seconds':time.perf_counter()-started,'cases':results,
            'complete':sum(x['passed'] for x in results),'expected':len(results)}
        (a.output/a.status_name).write_text(json.dumps(state,indent=2),encoding='utf8')
    def run(r,stage,cmd):
        r['stage']=stage
        print(json.dumps({'stage':stage,'identity':r['selection']['identity_sha256']}),flush=True)
        with (Path(r['directory'])/f'{stage}.log').open('w') as log:
            rc=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
        if rc:
            r.update(stage=f'{stage}_failed',returncode=rc);return False
        return True
    def replayargs(r):
        return ['--root',str(a.root),'--code',str(a.cpl/'code'),'--source',spec['source'],
            '--output',str(Path(r['directory'])/'replay')]
    captured=[]
    for r in results:
        save()
        if not run(r,'capture',[hp,str(scripts/'replay_reconstruction_video.py'),'capture',*replayargs(r),
                '--replay-follower','--record-offset',str(r['selection']['ordinal'])]):continue
        p=Path(r['directory'])/'replay'
        assert json.loads((p/'source_record.json').read_text())['identity_sha256']==r['selection']['identity_sha256']
        if not run(r,'observation_audit',[hp,str(scripts/'audit_replay_three_videos.py'),'--code',str(a.cpl/'code'),'--output',str(p)]):continue
        q=json.loads((p/'three_video_consistency_audit.json').read_text())
        if q['depth_clearance_mismatch_steps'] or q['per_step_dtg_max_error_m']>1e-4 or q['vertical_span_m']>=.5:
            r['stage']='observation_audit_failed';continue
        captured.append(r)
    save()
    def reconstruct(r):
        return run(r,'reconstruction',[gp,str(scripts/'replay_reconstruction_video.py'),'reconstruct',*replayargs(r)])
    with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(reconstruct,captured))
    save()
    for r in captured:
        if r['stage']!='reconstruction':continue
        p=Path(r['directory'])/'replay'
        if not run(r,'geometry_audit',[hp,str(scripts/'audit_replay_three_videos.py'),'--code',str(a.cpl/'code'),'--output',str(p)]):continue
        q=json.loads((p/'three_video_consistency_audit.json').read_text())
        if not q['available_evidence_consistency_passed']:
            r['stage']='geometry_audit_failed';continue
        if not run(r,'render',[hp,str(scripts/'render_clean_four_videos.py'),'--code',str(a.cpl/'code'),
            '--source',str(p),'--output',str(Path(r['directory'])/'videos')]):continue
        r.update(stage='complete',passed=True);save()
    save()
    print(json.dumps({'finished':True,'passed':sum(r['passed'] for r in results),'total':len(results)}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--cpl',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--ordinals',type=int,nargs='+',required=True)
    p.add_argument('--status-name',default='generation_status.json');main(p.parse_args())
