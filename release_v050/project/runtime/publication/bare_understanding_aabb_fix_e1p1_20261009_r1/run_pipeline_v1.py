"""New isolated smoke -> unchanged-readout audit -> full replay -> geometry-only scores."""
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'bare_understanding_iou_e1p1_20261009_r1'
SOURCE=HERE.parent/'bare_redo_und_readout_20261007_r1'

def rows(p): return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def audit(target, expected):
    eps=[r for r in rows(target/'rows_shard00.jsonl') if r.get('kind')=='episode']
    assert len(eps)==expected and len({r['identity'] for r in eps})==expected
    assert all(r['m0_ok'] and not r['error'] and not r['invalid'] and not r['gt_problems'] and not r['highres_mismatch'] for r in eps)
    old={(r['identity'],r['decision']):r for r in rows(OLD/'replay_full_r1/deployment_shard00.jsonl')}
    new=rows(target/'deployment_shard00.jsonl'); keys={(r['identity'],r['decision']) for r in new}
    assert len(keys)==len(new)
    qdiff=0.; shift=[]; clusters=0
    exact=['scene','category','native_query_locs_mtu3d','native_real_obj_mask','native_ground_logits','native_decision_logits',
           'package_sha256','map_sha256','readout_point_selected','runner_min_index_eligible']
    for r in new:
        o=old[(r['identity'],r['decision'])]
        for field in exact: assert r[field]==o[field], (r['identity'],r['decision'],field)
        a=r['deployment_audit']; b=o['deployment_audit']
        for field in ['reason','winner','n_points','n_proposals','persist_streak']:
            assert a.get(field)==b.get(field), (r['identity'],r['decision'],field)
        assert len(r['bbox_proposals'])==len(a['proposals'])==len(b['proposals'])
        for p,op,bb in zip(a['proposals'],b['proposals'],r['bbox_proposals']):
            assert p['n']==op['n']
            assert np.allclose(p['center_habitat'],op['center_habitat'],atol=1e-5,rtol=0)
            assert np.allclose(p['size_habitat'],op['size_habitat'],atol=1e-5,rtol=0)
            qdiff=max(qdiff,abs(p['q']-op['q'])); assert abs(p['q']-op['q'])<.001
            assert np.allclose(bb['size_habitat'],p['size_habitat'],atol=1e-6,rtol=0)
            assert np.allclose(bb['center_habitat'],(np.array(bb['min_habitat'])+bb['max_habitat'])/2,atol=1e-6,rtol=0)
            clusters+=1
        if r['winner'] is not None:
            assert r['bbox_winner']==r['bbox_proposals'][a['winner']]
            shift.append(float(np.linalg.norm(np.array(r['bbox_winner']['center_habitat'])-r['winner']['center_habitat'])))
        else: assert r['bbox_winner'] is None
    if expected==180:
        panel=json.loads((HERE/'panel.json').read_text())
        assert len(panel)==1010 and all((p['identity'],p['decision']) in keys for p in panel)
    return dict(passed=True,episodes=expected,deployment_rows=len(new),clusters=clusters,max_q_recompute_difference=qdiff,
                median_box_vs_waypoint_shift_m=float(np.median(shift)) if shift else None,
                original_confidence_preserved_for_scoring=True)

def main():
    status=dict(stage='unit_tests',pid=os.getpid(),started=time.time())
    def save(): (HERE/'pipeline_status.json').write_text(json.dumps(status,indent=2))
    def run(cmd, log, stage):
        with (HERE/log).open('x') as f:
            p=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='5',PYTHONDONTWRITEBYTECODE='1'))
            status.update(stage=stage,child_pid=p.pid,command=cmd);save()
            assert p.wait()==0, f'{stage} failed; see {log}'
    save()
    try:
        freeze=dict(code_sha256={p.name:sha(p) for p in HERE.glob('*.py')},
                    panel_sha256=sha(HERE/'panel.json'),protocol_sha256=sha(HERE/'EXPERIMENT_PLAN_ZH.md'),
                    original_confidence_sha256=sha(OLD/'replay_full_r1/deployment_shard00.jsonl'),
                    note='geometry export only; all weights, gates and confidence frozen; existing exploratory panel')
        (HERE/'preregistration_freeze.json').write_text(json.dumps(freeze,indent=2))
        run([sys.executable,'-B',str(HERE/'test_instrument_v1.py')],'unit_tests.log','unit_tests')
        # Choose a geometry-bearing smoke, without inspecting its GT/IoU result.
        prior=rows(OLD/'replay_full_r1/deployment_shard00.jsonl')
        identity=sorted({r['identity'] for r in prior if r['readout_point_selected']})[0]
        smoke=HERE/'replay_smoke_r1'; assert not smoke.exists()
        free=int(subprocess.check_output(['nvidia-smi','-i','5','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
        assert free>=4200, f'GPU5 insufficient free memory: {free}'
        common=[sys.executable,'-B',str(HERE/'replay_aabb_v1.py'),'--components',str(SOURCE/'components.json')]
        run(common+['--out',str(smoke),'--episodes',identity],'smoke_replay.log','smoke_running')
        result=audit(smoke,1);(HERE/'smoke_equivalence_audit.json').write_text(json.dumps(result,indent=2))
        full=HERE/'replay_full_r1'; assert not full.exists()
        run(common+['--out',str(full)],'full_replay.log','full_replay_running')
        result=audit(full,180);(HERE/'full_equivalence_audit.json').write_text(json.dumps(result,indent=2))
        (HERE/'full_status.json').write_text(json.dumps(dict(stage='full_replay_complete_ready_scoring',**result),indent=2))
        run([sys.executable,'-B',str(HERE/'score_aabb_v1.py')],'scoring_aabb_v1.log','scoring_running')
        status.update(stage='complete_ready_report',finished=time.time());save()
    except Exception:
        status.update(stage='blocked_pipeline',error=traceback.format_exc(),finished=time.time());save();raise

if __name__=='__main__': main()
