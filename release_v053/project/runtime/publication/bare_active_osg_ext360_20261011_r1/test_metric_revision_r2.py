"""Synthetic edge tests and independent paired-bootstrap checks; not human scores."""
import json
from pathlib import Path
import numpy as np
import object_choice_review_r2 as M
H=Path(__file__).resolve().parent;P=H/'object_choice_review_r2';SEL=H/'selection360.json';EXPECT=360;NSCENES=36
def main():
    result=dict(synthetic_unit_tests=M.tests());rows=json.loads((P/'per_episode.json').read_text());s=json.loads((P/'summary.json').read_text());by={(r['arm'],r['identity']):r for r in rows}
    ids=sorted({r['identity'] for r in rows});assert len(ids)==EXPECT and len(rows)==2*EXPECT and len({r['scene'] for r in rows})==NSCENES
    # Match original scene order before drawing seed42 samples.
    sel=json.loads(SEL.read_text())['episodes'];ids=[x['identity_sha256'] for x in sel];scene_of={x['identity_sha256']:x['scene_id'] for x in sel}
    order=list(dict.fromkeys(scene_of[i] for i in ids));pos={c:k for k,c in enumerate(order)};member=[pos[scene_of[i]] for i in ids]
    ix=np.random.default_rng(42).integers(0,len(order),(10000,len(order)));checks=0
    for radius in ('0.05','0.1','0.15'):
        for scope in ('radii','same_state'):
            left=[by['E1' if scope=='radii' else 'e1p1',i]['radii'][radius]['deployed' if scope=='radii' else 'native']['category_correct'] for i in ids]
            right=[by['e1p1',i]['radii'][radius]['deployed']['category_correct'] for i in ids]
            # Discrete rescue/harm integer contributions, independently reduce each sample.
            d=np.array([int(b)-int(a) for a,b in zip(left,right)],dtype=np.int64)
            ssum=[0]*len(order);scnt=[0]*len(order)
            for k,v in zip(member,d):ssum[k]+=int(v);scnt[k]+=1
            replicate=np.array([sum(ssum[j] for j in sample)/sum(scnt[j] for j in sample) for sample in ix])
            rr=s[scope][radius]['category_correct'];assert np.isclose(rr['baseline'],sum(left)/len(ids)) and np.isclose(rr['point'],sum(right)/len(ids))
            assert np.allclose(rr['ci95'],np.percentile(replicate,[2.5,97.5]),rtol=0,atol=1e-12)
            assert rr['rescue']==sum(b and not a for a,b in zip(left,right)) and rr['harm']==sum(a and not b for a,b in zip(left,right));checks+=1
    result.update(passed=True,independent_bootstrap_checks=checks,human_review_not_simulated=True)
    out=P/'bootstrap_audit.json';assert not out.exists();out.write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=='__main__':
    import argparse;ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=H);ap.add_argument('--selection',type=Path,default=H/'selection360.json')
    ap.add_argument('--expect',type=int,default=360);ap.add_argument('--scenes',type=int,default=36);a=ap.parse_args()
    P=a.out.resolve()/'object_choice_review_r2';SEL=a.selection.resolve();EXPECT=a.expect;NSCENES=a.scenes;assert H in P.parents
    main()
