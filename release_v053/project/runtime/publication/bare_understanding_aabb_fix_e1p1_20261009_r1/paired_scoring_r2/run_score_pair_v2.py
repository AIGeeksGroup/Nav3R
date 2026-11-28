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
SOURCE=HERE.parent
OLD=SOURCE.parent/'bare_understanding_iou_e1p1_20261009_r1'
def rows(p):return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def independent_iou(a,b):
    a=np.array(a,dtype=float);b=np.array(b,dtype=float)
    alo=a[:3]-a[3:]/2;ahi=a[:3]+a[3:]/2;blo=b[:3]-b[3:]/2;bhi=b[:3]+b[3:]/2
    v=np.maximum(np.minimum(ahi,bhi)-np.maximum(alo,blo),0).prod()
    return float(v/(a[3:].prod()+b[3:].prod()-v))

def main():
    st=dict(stage='validation',pid=os.getpid(),started=time.time())
    def save(): (HERE/'pair_status.json').write_text(json.dumps(st,indent=2))
    save()
    try:
        eps=[e for e in rows(SOURCE/'replay_full_r1/rows_shard00.jsonl') if e.get('kind')=='episode']
        assert len(eps)==180 and len({e['identity'] for e in eps})==180
        assert all(e['m0_ok'] and not e['error'] and not e['invalid'] and not e['gt_problems'] and not e['highres_mismatch'] for e in eps)
        rs=rows(SOURCE/'replay_full_r1/deployment_shard00.jsonl');by={(r['identity'],r['decision']):r for r in rs}
        assert len(by)==len(rs)==1461
        panel=json.loads((HERE/'panel.json').read_text());assert len(panel)==1010
        assert all((p['identity'],p['decision']) in by for p in panel)
        old={(r['identity'],r['decision']):r for r in rows(OLD/'replay_full_r1/deployment_shard00.jsonl')}
        for r in rs:
            assert all(r[k]==old[(r['identity'],r['decision'])][k] for k in ['native_query_locs_mtu3d','native_real_obj_mask','native_ground_logits','native_decision_logits'])
            assert len(r['bbox_proposals'])==len(r['deployment_audit']['proposals'])
            for g,m in zip(r['bbox_proposals'],r['deployment_audit']['proposals']):
                assert np.allclose(g['center_habitat'],(np.array(g['min_habitat'])+g['max_habitat'])/2,atol=1e-6,rtol=0)
                assert np.allclose(g['size_habitat'],m['size_habitat'],atol=1e-6,rtol=0)
            if r['winner'] is not None:assert r['bbox_winner']==r['bbox_proposals'][r['deployment_audit']['winner']]
        probe=rows(SOURCE/'same_input_diagnostic_r1/deployment_shard00.jsonl')
        assert len(probe)==9 and all(r['same_input_equal'] for r in probe)
        marker=[e for e in rows(SOURCE/'same_input_diagnostic_r1/rows_shard00.jsonl') if e.get('kind')=='episode']
        assert len(marker)==1 and marker[0]['m0_ok'] and not marker[0]['error'] and not marker[0]['gt_problems'] and not marker[0]['invalid']
        (HERE/'same_run_validation.json').write_text(json.dumps(dict(passed=True,episodes=180,decisions=1461,panel=1010,
            same_input_gpu_sample_decisions=9,old_cross_process_equivalence=False,no_sample_exclusions=True),indent=2))
        freeze=dict(code_sha256={p.name:sha(p) for p in HERE.glob('*.py')},panel_sha256=sha(HERE/'panel.json'),
            protocol_sha256=sha(HERE/'REPAIR_PROTOCOL_ZH.md'),sidecar_sha256=sha(HERE/'replay_full_r1/deployment_shard00.jsonl'))
        (HERE/'same_run_freeze.json').write_text(json.dumps(freeze,indent=2))
        for geom in ['mean','bbox']:
            with (HERE/f'score_{geom}.log').open('x') as log:
                p=subprocess.Popen([sys.executable,'-B',str(HERE/'score_same_run_v2.py'),'--geometry',geom],stdout=log,stderr=subprocess.STDOUT)
                st.update(stage=f'scoring_{geom}',child_pid=p.pid);save();assert p.wait()==0
        mean=rows(HERE/'scores_mean_v2/state_metrics.jsonl');bbox=rows(HERE/'scores_bbox_v2/state_metrics.jsonl')
        assert len(mean)==len(bbox)==1010
        scenes=sorted({r['scene'] for r in mean});si={s:i for i,s in enumerate(scenes)}
        sums=np.zeros((36,3));count=np.zeros(36);worst=0.;rescue={};harm={}
        for threshold in [.25,.5]:
            rescue[str(threshold)]=sum(b['visible'] and m['correct']<threshold<=b['correct'] for m,b in zip(mean,bbox))
            harm[str(threshold)]=sum(b['visible'] and b['correct']<threshold<=m['correct'] for m,b in zip(mean,bbox))
        for p,m,b in zip(panel,mean,bbox):
            assert (m['identity'],m['decision'])==(b['identity'],b['decision'])==(p['identity'],p['decision'])
            assert m['baseline']==b['baseline'] and m['point_selected']==b['point_selected']
            r=by[(p['identity'],p['decision'])];targets=json.loads((HERE/'gt_boxes_glb_v3'/f"{p['scene']}.json").read_text())['objects']
            gt=[targets[str(k)]['center']+targets[str(k)]['size'] for k in p['visible_target_ids']]
            ql=r['native_query_locs_mtu3d'];mask=r['native_real_obj_mask'];logits=r['native_ground_logits']
            choices=[k for k in range(len(mask)) if mask[k]]
            k=max(choices,key=lambda k:logits[k]) if choices else None
            native=None if k is None else [ql[k][j] for j in [0,2,1,3,5,4]]
            for arm,out in [('mean',m),('bbox',b)]:
                box=native
                if r['readout_point_selected']:
                    w=r['winner'] if arm=='mean' else r['bbox_winner'];box=w['center_habitat']+w['size_habitat']
                v=max((independent_iou(box,g) for g in gt),default=0) if box is not None else 0
                worst=max(worst,abs(v-out['correct']))
            if m['visible']:
                i=si[m['scene']];count[i]+=1
                sums[i]+=[int(b['correct']>=.25)-int(m['correct']>=.25),int(b['correct']>=.5)-int(m['correct']>=.5),b['correct']-m['correct']]
        assert worst<1e-12
        w=np.random.default_rng(42).multinomial(36,np.ones(36)/36,size=10000)
        boots=(w@sums)/(w@count)[:,None]
        ms=json.loads((HERE/'scores_mean_v2/summary.json').read_text());bs=json.loads((HERE/'scores_bbox_v2/summary.json').read_text())
        assert ms['localization']['micro'][0]==bs['localization']['micro'][0]
        summary=dict(verified=True,independent_iou_max_error=worst,scale=bs['scale'],
            baseline=bs['localization']['micro'][0],mean=ms['localization']['micro'][1],bbox=bs['localization']['micro'][1],
            bbox_minus_mean=(sums.sum(0)/count.sum()).tolist(),bbox_minus_mean_ci95=np.percentile(boots,[2.5,97.5],axis=0).tolist(),
            rescue=rescue,harm=harm,detection={t:dict(baseline=bs['detection'][t]['category_macro'][0],
                mean=ms['detection'][t]['category_macro'][1],bbox=bs['detection'][t]['category_macro'][1]) for t in ['0.25','0.5']},
            old_cross_process_equivalence_passed=False,interpretation='paired geometry-only effect in the same saved replay; original cross-process failure remains')
        (HERE/'paired_comparison.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
        st.update(stage='complete_ready_report',finished=time.time());save()
    except Exception:
        st.update(stage='blocked',error=traceback.format_exc(),finished=time.time());save();raise

if __name__=='__main__':main()
