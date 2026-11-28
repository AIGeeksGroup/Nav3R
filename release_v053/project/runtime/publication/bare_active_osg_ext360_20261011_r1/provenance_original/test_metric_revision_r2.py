"""Synthetic edge tests and independent paired-bootstrap checks; not human scores."""
import json
from pathlib import Path
import numpy as np
import object_choice_review_r2 as M
H=Path(__file__).resolve().parent;P=H/'object_choice_review_r2'
def main():
    result=dict(synthetic_unit_tests=M.tests());rows=json.loads((P/'per_episode.json').read_text());s=json.loads((P/'summary.json').read_text());by={(r['arm'],r['identity']):r for r in rows}
    ids=sorted({r['identity'] for r in rows});assert len(ids)==36 and len(rows)==72 and len({r['scene'] for r in rows})==36
    # Match original scene order before drawing seed42 samples.
    ids=[x['identity_sha256'] for x in json.loads((H/'selection36.json').read_text())['episodes']]
    ix=np.random.default_rng(42).integers(0,36,(10000,36));checks=0
    for radius in ('0.05','0.1','0.15'):
        for scope in ('radii','same_state'):
            left=[by['E1' if scope=='radii' else 'e1p1',i]['radii'][radius]['deployed' if scope=='radii' else 'native']['category_correct'] for i in ids]
            right=[by['e1p1',i]['radii'][radius]['deployed']['category_correct'] for i in ids]
            # Discrete rescue/harm integer contributions, independently reduce each sample.
            d=np.array([int(b)-int(a) for a,b in zip(left,right)],dtype=np.int64)
            replicate=np.array([sum(int(d[j]) for j in sample)/36 for sample in ix])
            rr=s[scope][radius]['category_correct'];assert np.isclose(rr['baseline'],sum(left)/36) and np.isclose(rr['point'],sum(right)/36)
            assert np.allclose(rr['ci95'],np.percentile(replicate,[2.5,97.5]),rtol=0,atol=1e-15)
            assert rr['rescue']==sum(b and not a for a,b in zip(left,right)) and rr['harm']==sum(a and not b for a,b in zip(left,right));checks+=1
    result.update(passed=True,independent_bootstrap_checks=checks,human_review_not_simulated=True)
    out=P/'bootstrap_audit.json';assert not out.exists();out.write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=='__main__':main()
