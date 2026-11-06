"""Only repair schema: geometry-only legacy export receives same saved winner q."""
import argparse,hashlib,importlib.util,json,os,subprocess,sys,time,traceback
from pathlib import Path
BASE=Path(__file__).resolve().parent;HERE=BASE/'scoring_r3'
SOURCE=BASE.parent/'bare_understanding_aabb_fix_e1p1_20261009_r1/paired_scoring_r2/score_same_run_v2.py'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def mapped(r,arm):
    if arm=='split':return r
    r=dict(r);w=r['legacy_winner'];b=r['legacy_bbox_winner']
    assert (w is None)==(b is None)
    combined=None if w is None else dict(b,q=w['q'])
    if w is not None:assert w['q']==r['legacy_audit']['proposals'][r['legacy_audit']['winner']]['q']
    r.update(winner=combined,bbox_winner=combined,readout_point_selected=r['legacy_readout_point_selected'])
    return r
def worker(arm):
    f=json.loads((BASE/'same_run_freeze.json').read_text());assert sha(SOURCE)==f['scorer_source_sha256']
    spec=importlib.util.spec_from_file_location('fixed_score',SOURCE);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    m.HERE=HERE;original=m.readrows
    m.readrows=lambda p:[mapped(r,arm) for r in original(p)] if p.name=='deployment_shard00.jsonl' else original(p)
    sys.argv=[str(SOURCE),'--geometry','mean' if arm=='legacy' else 'bbox'];m.main()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--arm',choices=['legacy','split']);a=ap.parse_args()
    if a.arm:worker(a.arm);return
    assert not HERE.exists();HERE.mkdir()
    f=json.loads((BASE/'same_run_freeze.json').read_text())
    for n in list(f['code_sha256'])+['same_run_freeze.json','same_run_validation.json','panel.json','gt_boxes_glb_v3','PREREG_METRICS_ZH.md','replay_full_r1']:
        (HERE/n).symlink_to(BASE/n,target_is_directory=(BASE/n).is_dir())
    assert json.loads((BASE/'same_run_validation.json').read_text())['passed']
    with (HERE/'scoring_amendment_r3.json').open('x') as out:
        json.dump(dict(code_sha256=sha(Path(__file__)),source_sha256=sha(SOURCE),reason='legacy AABB exporter geometry lacks q; join exact same-row legacy winner q',
              metrics_gates_weights_data_unchanged=True,failed_score_outputs_preserved=True),out,indent=2)
    s=dict(stage='starting',pid=os.getpid(),started=time.time())
    def save():(BASE/'score_resume_status_r3.json').write_text(json.dumps(s,indent=2))
    save()
    try:
        test=dict(legacy_winner={'q':.7},legacy_bbox_winner={'center_habitat':[1,2,3],'size_habitat':[1,1,1]},legacy_audit={'winner':0,'proposals':[{'q':.7}]},legacy_readout_point_selected=True)
        z=mapped(test,'legacy');assert z['winner']['q']==.7 and 'q' not in test['legacy_bbox_winner'] and mapped(test,'split') is test
        for arm in ['legacy','split']:
            with (HERE/f'{arm}.log').open('x') as log:
                p=subprocess.Popen([sys.executable,'-B',str(Path(__file__)),'--arm',arm],stdout=log,stderr=subprocess.STDOUT)
                s.update(stage='cpu_scoring',arm=arm,child_pid=p.pid);save();assert p.wait()==0,arm
        s.update(stage='complete_ready_report',finished=time.time());save()
    except Exception:
        s.update(stage='blocked_scoring_r3',error=traceback.format_exc(),finished=time.time());save();raise
if __name__=='__main__':main()
