"""All-sequence comparison, with no adaptive pass threshold or selection."""
import json
import math
from pathlib import Path
import statistics

BASE=Path(__file__).resolve().parent
KEYS=['raw_acc','raw_comp','metric_acc','metric_comp','raw_nc','metric_nc','acc','comp']

def pairs(old,new,label):
    a={r['scene_id']:r for r in old}
    b={r['scene_id']:r for r in new}
    assert a.keys()==b.keys(),(label,sorted(a.keys()-b.keys()),sorted(b.keys()-a.keys()))
    rows=[]
    for key in a:
        assert a[key]['num_views']==b[key]['num_views']
        row={'dataset':label,'scene_id':key,'num_views':a[key]['num_views'],'metrics':{}}
        for metric in KEYS:
            x,y=a[key][metric],b[key][metric]
            assert math.isfinite(x) and math.isfinite(y)
            row['metrics'][metric]={'historical':x,'retrained':y,'delta':y-x,'relative_delta_percent':100*(y-x)/x if x else None}
        rows.append(row)
    return rows

def aggregate(rows):
    out={}
    for metric in KEYS:
        old=statistics.mean(r['metrics'][metric]['historical'] for r in rows)
        new=statistics.mean(r['metrics'][metric]['retrained'] for r in rows)
        out[metric]={'historical':old,'retrained':new,'delta':new-old,
                     'relative_delta_percent':100*(new-old)/old if old else None,
                     'max_absolute_per_sequence_difference':max(abs(r['metrics'][metric]['delta']) for r in rows)}
    return out

def main():
    hmout=BASE/'hm3d_eval_r1'
    exout=BASE/'external_eval_r1'
    assert json.loads((hmout/'evaluation_receipt.json').read_text())['passed']
    assert json.loads((exout/'evaluation_receipt.json').read_text())['passed']
    old=json.loads((BASE/'historical_metrics.json').read_text())
    new=json.loads((hmout/'HM3D/metrics.json').read_text())
    rows=pairs(old['scenes'],new['scenes'],'HM3D')
    for dataset in ['7scenes','NRGBD']:
        olde=json.loads((BASE/f'historical_external_{dataset}_metrics.json').read_text())
        newe=json.loads((exout/dataset/'metrics.json').read_text())
        rows+=pairs(olde['per_scene'],newe['per_scene'],dataset)
    training=json.loads((BASE/'formal_r1/training_integrity_audit.json').read_text())
    manifest=json.loads((BASE/'formal_r1/adapter_manifest.json').read_text())
    out={'comparison_scope':'Fresh historical-recipe retraining vs archived original measurements; not original checkpoint recovery',
         'historical_weights_recovered':False,'retrained_weight_sha256':manifest['retrained_network_sha256'],
         'historical_weight_sha256':manifest['historical_missing_sha256'],
         'architecture_and_freezing_verified':training['passed'],
         'training_steps':training['completed_steps'],'no_test_based_selection':True,
         'same_seed_does_not_guarantee_cross_environment_bitwise_retraining':True,
         'aggregate_weighting':'Equal sequence weights; external = 18 SevenScenes + 9 NRGBD, not equal dataset means',
         'groups':{},'pairs':rows,
         'historical_gate':old['loaded_hint_gate'],'retrained_gate':new['loaded_hint_gate']}
    for label,names in [('HM3D',['HM3D']),('7scenes',['7scenes']),('NRGBD',['NRGBD']),('External27',['7scenes','NRGBD'])]:
        sub=[r for r in rows if r['dataset'] in names]
        out['groups'][label]={'sequence_count':len(sub),'metrics':aggregate(sub)}
    target=BASE/'reproduction_comparison.json'
    assert not target.exists()
    target.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items() if k!='pairs'},indent=2))

if __name__=='__main__':main()
