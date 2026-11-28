"""Aggregate real independent reviews only; never substitute machine or unfilled labels."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--package',type=Path,required=True);ap.add_argument('--reviewer1',type=Path,required=True);ap.add_argument('--reviewer2',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    assert not a.out.exists(),'Use a new output directory; preserve prior reviews.'
    d1=json.loads(a.reviewer1.read_text());d2=json.loads(a.reviewer2.read_text())
    assert d1.get('reviewer_name') and d2.get('reviewer_name') and d1['reviewer_name']!=d2['reviewer_name'],'Two distinct named human reviewers required.'
    assert d1.get('independent_review') is True and d2.get('independent_review') is True
    accepted={'correct','incorrect','uncertain'};maps=[]
    for d in (d1,d2):
        m={x['card_id']:x['label'] for x in d['cards']};assert len(m)==len(d['cards'])==108
        assert set(m.values())<=accepted,'Incomplete labels; no score is produced.';maps.append(m)
    secret=json.loads((a.package/'private_mapping.json').read_text());assert set(maps[0])==set(maps[1])=={x['card_id'] for x in secret}
    result=[]
    for x in secret:
        one,two=(m[x['card_id']] for m in maps)
        status=one if one==two and one!='uncertain' else 'uncertain'
        result.append(dict(**x,reviewer1_label=one,reviewer2_label=two,consensus=status))
    own=[x for x in result if x['arm']!='same_state_native'];scenes=sorted({x['scene'] for x in own});assert len(scenes)==36
    by={(x['arm'],x['scene']):x for x in own};report=dict(n_per_arm=36,reviewer_agreement_all_cards=sum(x['reviewer1_label']==x['reviewer2_label'] for x in result)/108,arms={})
    for arm in ('E1','e1p1'):
        rows=[by[arm,s] for s in scenes];counts={v:sum(x['consensus']==v for x in rows) for v in accepted}
        report['arms'][arm]=dict(counts=counts,confirmed_correct_rate=counts['correct']/36,possible_correct_rate_upper=(counts['correct']+counts['uncertain'])/36)
    left=np.array([by['E1',s]['consensus']=='correct' for s in scenes],float);right=np.array([by['e1p1',s]['consensus']=='correct' for s in scenes],float);delta=right-left
    ix=np.random.default_rng(42).integers(0,36,(10000,36));report['confirmed_difference']=dict(value=float(delta.mean()),ci95=np.quantile(delta[ix].mean(1),[.025,.975]).tolist(),note='Confirmed correct only; unresolved cases separately bounded, not deleted.')
    report['source_sha256']={str(p):sha(p) for p in (a.reviewer1,a.reviewer2,a.package/'private_mapping.json')}
    a.out.mkdir();(a.out/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2));(a.out/'per_card.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
