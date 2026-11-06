"""Validate completed deployment smoke, freeze protocol SHA, run one shared replay."""
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'bare_redo_und_readout_20261007_r1'


def rows(p):return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def main():
    status=dict(stage='validating_deployment_smoke',started=time.time(),pid=os.getpid())
    def save():(HERE/'full_status.json').write_text(json.dumps(status,indent=2))
    save()
    try:
        gt=json.loads((HERE/'gt_glb_status_v3.json').read_text())
        assert gt['stage']=='gt_glb_complete_ready_evaluator' and gt['completed']==36
        smoke=rows(HERE/'deployment_smoke/rows_shard00.jsonl')
        markers=[x for x in smoke if x.get('kind')=='episode'];assert len(markers)==1
        ep=markers[0]
        assert ep['m0_ok'] and not ep['error'] and not ep['invalid'] and not ep['gt_problems'] and not ep['highres_mismatch']
        deployed=rows(HERE/'deployment_smoke/deployment_shard00.jsonl')
        by={r['decision']:r for r in deployed}
        assert len(by)==len(deployed)
        old={r['decision']:r for r in rows(SOURCE/'runs/r5_v1_2/readout_rows.jsonl') if r['identity']==ep['identity']}
        checks=[]
        for dec in ep['slots']:
            assert dec in by, 'missing deployment decision'
            assert by[dec]['readout_point_selected']==old[dec]['e1']['M5t09']['took'], 'smoke deployment gate differs from accepted prior readout'
            checks.append(dict(decision=dec,point_selected=by[dec]['readout_point_selected'],previous_decision_present=dec==0 or dec-1 in by))
        assert all(c['previous_decision_present'] for c in checks)
        (HERE/'deployment_smoke_audit.json').write_text(json.dumps(dict(passed=True,checks=checks),indent=2))
        names=['replay_deployment_v1.py','metrics_v1.py','PREREG_METRICS_ZH.md','gt_glb_v3.py','run_full_v1.py']
        freeze=dict(time=time.time(),scale=dict(episodes=180,scenes=36,states=1010),gpu=5,training=False,
                    code_sha256={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in names},
                    components_path=str(SOURCE/'components.json'),components_sha256=hashlib.sha256((SOURCE/'components.json').read_bytes()).hexdigest(),
                    e1p1_components_path=str(SOURCE/'components_e1p1.json'),e1p1_components_sha256=hashlib.sha256((SOURCE/'components_e1p1.json').read_bytes()).hexdigest(),
                    panel_sha256=hashlib.sha256((HERE/'panel.json').read_bytes()).hexdigest(),
                    note='existing known state panel, exploratory supplemental metrics; frozen original deployment; no selection by results')
        target=HERE/'replay_full_r1';assert not target.exists(), 'never overwrite an existing batch'
        (HERE/'preregistration_freeze.json').write_text(json.dumps(freeze,indent=2))
        free=int(subprocess.check_output(['nvidia-smi','-i','5','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
        if free<4200:
            status.update(stage='waiting_gpu5_resource',free_mib=free);save()
        while free<4200:
            time.sleep(1200)
            free=int(subprocess.check_output(['nvidia-smi','-i','5','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='5',PYTHONDONTWRITEBYTECODE='1')
        cmd=[sys.executable,'-B',str(HERE/'replay_deployment_v1.py'),'--components',str(SOURCE/'components.json'),'--out',str(target)]
        with (HERE/'full_replay.log').open('w') as log:
            child=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env)
            status.update(stage='full_replay_running',child_pid=child.pid,command=cmd,free_mib_at_start=free,eta_minutes=[80,110]);save()
            code=child.wait()
        assert code==0, f'replay return code {code}'
        full=rows(target/'rows_shard00.jsonl')
        eps=[x for x in full if x.get('kind')=='episode']
        assert len(eps)==180 and len({x['identity'] for x in eps})==180
        failures=[x for x in eps if not x['m0_ok'] or x['error'] or x['invalid'] or x['gt_problems'] or x['highres_mismatch']]
        assert not failures, f'replay integrity failed {len(failures)} episodes; preserve all, no exclusion'
        side=rows(target/'deployment_shard00.jsonl')
        keys={(x['identity'],x['decision']) for x in side};assert len(keys)==len(side)
        panel=json.loads((HERE/'panel.json').read_text())
        missing=[(x['identity'],x['decision']) for x in panel if (x['identity'],x['decision']) not in keys]
        assert not missing, f'no-cloud states need explicit native-only readout, not silent removal: {len(missing)}'
        status.update(stage='full_replay_complete_ready_scoring',completed=180,deployment_rows=len(side),panel_states=len(panel))
    except Exception:status.update(stage='blocked_full_pipeline',error=traceback.format_exc())
    status['finished']=time.time();save()
    if status['stage'].startswith('blocked'):raise SystemExit(1)


if __name__=='__main__':main()
