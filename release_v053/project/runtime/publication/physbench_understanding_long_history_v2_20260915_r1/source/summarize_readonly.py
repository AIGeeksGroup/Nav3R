"""Read-only progress/results; score completed label files only, never rerun policy."""
import argparse,collections,json
from pathlib import Path

def summarize(root,kind):
    cells=collections.defaultdict(list);rows=[];jobs=[]
    for d in sorted((root/'runs').glob(kind+'_*')):
        paired=d/'rollout/paired_evaluation.jsonl'
        raw=[json.loads(l) for l in paired.open()] if paired.exists() else []
        recs=[json.loads(l) for p in (d/'rollout').glob('records*.jsonl') for l in p.open()]
        score=[]
        for p in (d/'semantic_evaluation').glob('*.json'):
            a=json.loads(p.read_text())
            if 'long_history' not in a:continue
            a['source_file']=str(p);score.append(a);rows.append(a)
            for arm in ['baseline','correct_deployed','correct_raw_v182']:
                cells[(a['controller'],a['long_history']['stage'],arm)].append(a)
        jobs.append(dict(tag=d.name,completed_routes=len(recs),recorded_decisions=len(raw),scored_snapshots=len(score)))
    tables=[]
    for (controller,stage,arm),values in sorted(cells.items()):
        observed=[x for x in values if x['observed_target']]
        correct=sum(int(x['arms'][arm]['observed_target_grounding_correct']) for x in values)
        tables.append(dict(controller=controller,stage=stage,arm=arm,snapshots=len(values),observed=len(observed),
            correct=correct,unconditional_rate=correct/len(values),osg_rate=correct/len(observed) if observed else None,
            with_positive_candidate=sum(bool(x['proposal_recall']) for x in observed),
            unresolved_unknown=sum(int(x['arms'][arm]['unknown_upper_bound'])-int(x['arms'][arm]['observed_target_grounding_correct']) for x in values)))
    diffs=[]
    for stage in ['early','middle','late']:
        units=collections.defaultdict(list)
        for x in rows:
            if x['long_history']['stage']!=stage or not x['observed_target']:continue
            b=x['arms']['baseline'];p=x['arms']['correct_deployed']
            units[(x['scene'],x['controller'])].append(int(p['observed_target_grounding_correct'])-int(b['observed_target_grounding_correct']))
        scene_values=collections.defaultdict(list)
        for (scene,controller),v in units.items():scene_values[scene].append(sum(v)/len(v))
        delta=sum(sum(v)/len(v) for v in scene_values.values())/len(scene_values) if scene_values else None
        diffs.append(dict(stage=stage,scene_macro_osg_delta=delta,eligible_scenes=len(scene_values),eligible_scene_route_units=len(units)))
    return dict(kind=kind,jobs=jobs,tables=tables,scene_macro_differences=diffs,
        implementation_audit=json.loads((root/'smoke_audit.json').read_text()) if (root/'smoke_audit.json').exists() else None,
        interpretation='smoke is not late performance evidence; partial results remain partial; OSG missing denominator is not zero')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--kind',default='smoke');a=p.parse_args()
    print(json.dumps(summarize(a.root,a.kind),ensure_ascii=False,indent=2))
