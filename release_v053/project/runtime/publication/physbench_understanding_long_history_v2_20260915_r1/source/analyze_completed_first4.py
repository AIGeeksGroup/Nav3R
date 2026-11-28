"""Post-run read-only audit. No model calls, no changes to policy or raw records."""
import argparse, collections, hashlib, json, sys
from pathlib import Path
import numpy as np

ARMS = ['baseline', 'correct_deployed', 'correct_raw_v182']
def read(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def mean(xs): return float(np.mean(xs)) if xs else None
def ci(xs):
    if not xs: return None
    a=np.asarray(xs,float); rng=np.random.default_rng(20260915)
    sims=a[rng.integers(len(a),size=(10000,len(a)))].mean(1)
    return dict(mean=float(a.mean()),ci95=np.quantile(sims,[.025,.975]).tolist(),clusters=len(xs),
                inferentially_adequate=False if len(xs)<2 else None)
def main(root):
    from long_history_support import select_rows
    from summarize_readonly import summarize
    pre=read(root/'preregistration.json')
    integrity={k:sha(root/k)==v for k,v in pre['source_sha256'].items()}
    assert all(integrity.values()),integrity
    selection=read(root/'overlay/selection36.json')
    embedded=selection.pop('selection_sha256')
    canonical=hashlib.sha256(json.dumps(selection,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    assert canonical==embedded==pre['selection_sha256']
    completed=read(root/'formal_r1_controller_completion.json')
    assert len(completed)==2 and all(x['navigation_exit']==x['semantic_exit']==0 for x in completed)
    rows=[]; records={}; allpairs=[]; audits={}; counter=collections.Counter(); hashes={}
    for controller in ['baseline','correct']:
        d=root/'runs'/('formal_r1_'+controller)
        audits[controller]=read(d/'interface_audit.json'); assert audits[controller]['passed']
        pairs=[json.loads(l) for l in (d/'rollout/paired_evaluation.jsonl').read_text().splitlines()]
        chosen=select_rows(pairs)
        keys={(x['pair']['episode_identity_sha256'],x['pair']['decision_index']) for x in chosen}
        labels=[read(f) for f in (d/'semantic_evaluation').glob('*.json') if f.name not in ['sensor_audits.json','evaluation_complete.json']]
        assert keys=={(x['identity'],x['decision_index']) for x in labels}
        lookup={(x['pair']['episode_identity_sha256'],x['pair']['decision_index']):x for x in pairs}
        sensors=read(d/'semantic_evaluation/sensor_audits.json')
        assert min(x['depth_fraction_within_1mm'] for x in sensors)>=.999
        audits[controller]['semantic_frames']=len(sensors)
        audits[controller]['min_depth_fraction_within_1mm']=min(x['depth_fraction_within_1mm'] for x in sensors)
        for f in (d/'rollout').glob('records*.jsonl'):
            hashes[str(f.relative_to(root))]=sha(f)
            for l in f.read_text().splitlines():
                a=json.loads(l); records[(a['identity_sha256'],controller)]=a
                assert a['maximum_episode_steps']==500 and a['initial_scan_steps']==12
                assert a['stop_called'] or a['steps']==500
                assert not a['official_goal_coordinates_passed_to_policy']
                assert not a['official_goal_coordinates_passed_to_low_level_controller']
                assert not a['simulator_semantic_sensor_enabled']
                assert sum(x['pair']['episode_identity_sha256']==a['identity_sha256'] for x in pairs)==a['decision_count']
                for t in a['decision_trace']:
                    au=t['details'].get('v183_active_class_safe_audit') or {}
                    if au:counter['v183_accept' if au.get('accept_point_branch') else 'v183_reject']+=1
                    if au.get('early_forced_frontier'):counter['v183_early_protected']+=1
        for a in labels:
            pair=lookup[(a['identity'],a['decision_index'])]['pair']
            assert pair['same_state'] and not pair['teacher_used_by_model']
            assert a['gt_loaded_after_predictions']
            b=a['arms']['baseline']; v=a['arms']['correct_deployed']
            point=pair['point_evidence_summary'];cov=point.get('local_coverage')
            rows.append({k:a[k] for k in ['identity','scene','controller','decision_index','long_history','observed_target','current_target_visible','proposal_recall','support_match_fraction','arms']} | dict(local_coverage=cov,
                local_coverage_bin='no_objects' if cov is None else ('low' if cov<.25 else 'medium' if cov<.75 else 'high'),
                source_pair_sha256=a['source_pair_sha256'],support_sha256=a['support_sha256']))
        for a in pairs:
            p=a['pair']; ids=[i for i,(v,o) in enumerate(zip(p['candidate_valid'],p['candidate_is_object'])) if v and o]
            def arg(arm): return max(ids,key=lambda i:p[arm]['ground_logits'][i]) if ids else None
            counter['natural_decisions']+=1
            counter['fusion_active']+=int(p['fusion_active'])
            for arm in ARMS[1:]:
                counter[arm+'_logits_changed']+=int(p[arm]['ground_logits']!=p['baseline']['ground_logits'])
                counter[arm+'_object_top1_changed']+=int(arg(arm)!=arg('baseline'))
            assert p['correct_deployed']['decision_logits']==p['baseline']['decision_logits']
            allpairs.append(a)
    assert len(records)==8
    stages=[]
    for stage in ['early','middle','late']:
        xs=[x for x in rows if x['long_history']['stage']==stage]; obs=[x for x in xs if x['observed_target']]
        units=collections.defaultdict(list)
        for x in obs:units[(x['scene'],x['controller'])].append(x)
        byscene=collections.defaultdict(list)
        for (s,c),vs in units.items():byscene[s].append({arm:mean([int(x['arms'][arm]['observed_target_grounding_correct']) for x in vs]) for arm in ARMS})
        scene_scores={s:{arm:mean([x[arm] for x in vs]) for arm in ARMS} for s,vs in byscene.items()}
        delta=[v['correct_deployed']-v['baseline'] for v in scene_scores.values()]
        score={arm:dict(micro_correct=sum(x['arms'][arm]['observed_target_grounding_correct'] for x in obs),micro_n=len(obs),
            scene_macro=mean([v[arm] for v in scene_scores.values()])) for arm in ARMS}
        stages.append(dict(stage=stage,snapshots=len(xs),reached_scene_routes=len({(x['scene'],x['controller']) for x in xs}),
            reached_scenes=len({x['scene'] for x in xs}),observed_snapshots=len(obs),proposal_positive=sum(x['proposal_recall'] for x in obs),
            scene_scores=scene_scores,score=score,primary_same_state_difference=ci(delta),
            balanced_two_route_scenes=[s for s,v in byscene.items() if len(v)==2],
            selected_object_switches=sum(x['arms']['baseline']['predicted_candidate']!=x['arms']['correct_deployed']['predicted_candidate'] for x in xs),
            rescue=sum(not x['arms']['baseline']['observed_target_grounding_correct'] and x['arms']['correct_deployed']['observed_target_grounding_correct'] for x in obs),
            harm=sum(x['arms']['baseline']['observed_target_grounding_correct'] and not x['arms']['correct_deployed']['observed_target_grounding_correct'] for x in obs),
            local_coverage_mean=mean([x['local_coverage'] for x in xs if x['local_coverage'] is not None])))
    trajectories=[]; navigation={}
    for identity in sorted({k[0] for k in records}):
        a=records[(identity,'baseline')];b=records[(identity,'correct')]
        projection=lambda r:[(t['action'],t.get('displacement_m'),t.get('evaluation_only_dtg_m')) for t in r['action_trace']]
        trajectories.append(dict(identity=identity,scene=a['scene_id'],category=a['object_category'],baseline_steps=a['steps'],correct_steps=b['steps'],
            stop_baseline=a['stop_called'],stop_correct=b['stop_called'],baseline_dtg=a['final_dtg_m'],correct_dtg=b['final_dtg_m'],
            action_names_exact=[t['action'] for t in a['action_trace']]==[t['action'] for t in b['action_trace']],
            action_displacement_dtg_projection_exact=projection(a)==projection(b),reached_late=a['steps']>200 or b['steps']>200))
    for ctl in ['baseline','correct']:
        rs=[v for (i,c),v in records.items() if c==ctl]
        navigation[ctl]=dict(n=len(rs),stop_sr025=mean([int(v['stop_called'] and v['final_dtg_m']<=.25) for v in rs]),
            mean_dtg=mean([v['final_dtg_m'] for v in rs]),stop_spl025=mean([float(v['spl_025m'])*int(v['stop_called'] and v['final_dtg_m']<=.25) for v in rs]),
            stop_sr010=mean([int(v['stop_called'] and v['final_dtg_m']<=.1) for v in rs]))
    return dict(schema='long-history-first4-completion/v1',complete_authorized_first4=True,full36_complete=False,
        analysis_sha256=sha(Path(__file__)),source_integrity=integrity,record_hashes=hashes,interface_audits=audits,
        wall_seconds=max(x['finished'] for x in completed)-min(x['started'] for x in completed),
        stages=stages,decision_diagnostics=dict(counter),navigation=navigation,trajectories=trajectories,snapshots=rows,
        known_scope_limits=['Only first4 authorized, only one late scene: no population confidence from a degenerate bootstrap.',
            'Natural-decision slot scores, not post-STOP endpoint semantic scores.',
            'Corrected distance-proxy Ground/Decision/Joint and rendered candidate overlay QA not completed in this first4 report.',
            'Exact action/displacement/DTG projection does not assert full hidden simulation state equality.'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    j=main(a.root)
    with a.output.open('x') as f:json.dump(j,f,indent=2)
    print(json.dumps({k:v for k,v in j.items() if k not in ['snapshots','source_integrity','record_hashes','interface_audits']},indent=2))
