"""EXT360 smoke (new file).  Routes: `setup_and_run.py run --smoke` (one 3-episode chunk per arm on rank-0 identities
already run in the original package; arm dirs smoke_E1 / smoke_e1p1).  This script then
  score --gpu G : GT semantic scoring of the smoke shards (score_active.py run, Habitat on GPU 4/6/7) and the automatic
                  chain (aggregate -> object choice -> identity -> bootstrap audit) into smoke_scoring/;
  compare       : navigation outcomes / action sequences / recorder outputs / state scores against the ORIGINAL records."""
import json, os, subprocess, sys
from pathlib import Path
import numpy as np

H = Path(__file__).resolve().parent; PUB = H.parent; R = PUB.parent
ORIG = PUB / 'bare_active_osg_e1p1_20261011_r1'
PY = R / 'physbench_envs/envs/physbench-objectnav-habitat39/bin/python'
WRK = R / 'physbench_envs/envs/physbench-objectnav-mtu3d/bin/python'
OUT = H / 'smoke_scoring'
ARMS = (('E1', 'smoke_E1'), ('e1p1', 'smoke_e1p1'))
SEL = H / 'selection_smoke_r0.json'
sys.path.insert(0, str(H)); import ext360_common as CB  # noqa: E402
KEYS = ('success', 'success_010m', 'success_025m', 'spl_010m', 'steps', 'final_dtg_m', 'path_length_m', 'collisions', 'stop_called', 'decision_count')


def J(p): return json.loads(Path(p).read_text())


def gpu_free():
    x = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'], text=True)
    return {int(a): int(b) for a, b in [l.split(',') for l in x.strip().splitlines()]}


def shards(root):
    return [d for d in sorted((root / 'runs').iterdir()) if d.is_dir() and CB.validated_complete_ids(d)]


def score(gpu):
    assert gpu in (4, 6, 7), 'Habitat only on GPUs 4/6/7'
    assert J(H / 'smoke_status.json')['stage'] == 'smoke_routes_complete'
    assert not OUT.exists(); OUT.mkdir()
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
    for _, armdir in ARMS:
        for d in shards(H / armdir):
            assert gpu_free()[gpu] >= 4096, ('GPU busy', gpu)
            with (d / 'semantic_scoring_r1.log').open('x') as log:
                r = subprocess.run([str(PY), str(H / 'score_active.py'), 'run', '--run', str(d), '--gpu', str(gpu)], stdout=log, stderr=subprocess.STDOUT,
                                   env=dict(env, CUDA_VISIBLE_DEVICES=str(gpu)))
            assert r.returncode == 0 and (d / 'semantic_scores_r1/complete.json').exists(), ('semantic scoring failed', str(d))
    env['CUDA_VISIBLE_DEVICES'] = ''
    common = ['--data-root', str(H), '--arm-prefix', 'smoke_', '--selection', str(SEL), '--expect', '3']
    for name, cmd in [('aggregate.log', [str(PY), str(H / 'score_active.py'), 'aggregate', '--out', str(OUT)] + common),
                      ('object_choice.log', [str(WRK), str(H / 'object_choice_review_r2.py'), '--summary', str(OUT / 'summary_r1'), '--out', str(OUT), '--scenes', '3'] + common),
                      ('identity.log', [str(WRK), str(H / 'score_identity_r1.py'), '--summary', str(OUT / 'summary_r1'), '--out', str(OUT)] + common),
                      ('bootstrap_audit.log', [str(WRK), str(H / 'test_metric_revision_r2.py'), '--out', str(OUT), '--selection', str(SEL), '--expect', '3', '--scenes', '3'])]:
        with (OUT / name).open('x') as f:
            r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=str(H))
        assert r.returncode == 0, (name, (OUT / name).read_text()[-4000:])


def records(root, want):
    out = {}
    for d in sorted((root / 'runs').iterdir()):
        if not d.is_dir() or not CB.validated_complete_ids(d): continue
        for f in d.glob('rollout/records_*.jsonl'):
            for line in f.open():
                if not line.endswith('\n'): continue
                r = json.loads(line)
                if r.get('status') == 'complete' and r['identity_sha256'] in want:
                    assert r['identity_sha256'] not in out; out[r['identity_sha256']] = r
    return out


def rows(root, want, rel):
    out = {}
    for d in sorted((root / 'runs').iterdir()):
        if not d.is_dir() or not (d / rel).exists(): continue
        ok = CB.validated_complete_ids(d) & want
        for line in (d / rel).read_text().split('\n')[:-1]:
            r = json.loads(line)
            if r['identity'] in ok:
                k = (r['identity'], r['decision']); assert k not in out; out[k] = r
    return out


def maxdiff(x, y):
    m = 0.0
    if isinstance(x, dict) and isinstance(y, dict):
        for k in set(x) & set(y): m = max(m, maxdiff(x[k], y[k]))
    elif isinstance(x, list) and isinstance(y, list) and len(x) == len(y):
        for u, v in zip(x, y): m = max(m, maxdiff(u, v))
    elif isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool) and not isinstance(y, bool):
        m = abs(float(x) - float(y))
    return m


def compare():
    want = {e['identity_sha256'] for e in J(SEL)['episodes']}; rep = dict(identities=sorted(want), arms={})
    for arm, armdir in ARMS:
        new, old = records(H / armdir, want), records(ORIG / arm, want)
        assert set(new) == set(old) == want, (arm, len(new), len(old))
        nav = {}
        for i in sorted(want):
            a, b = new[i], old[i]
            nav[i[:12]] = dict(scene=a['scene_id'], category=a['object_category'],
                               scalars_equal={k: a.get(k) == b.get(k) for k in KEYS},
                               new=dict((k, a.get(k)) for k in ('success_010m', 'steps', 'final_dtg_m', 'decision_count')),
                               actions_equal=[s['action'] for s in a['action_trace']] == [s['action'] for s in b['action_trace']],
                               step_dtg_equal=[s.get('evaluation_only_dtg_m') for s in a['action_trace']] == [s.get('evaluation_only_dtg_m') for s in b['action_trace']],
                               is_object_sequence_equal=[d['is_object_target'] for d in a['decision_trace']] == [d['is_object_target'] for d in b['decision_trace']],
                               max_target_world_diff_m=maxdiff([d.get('target_world') for d in a['decision_trace']], [d.get('target_world') for d in b['decision_trace']]),
                               max_ground_logit_diff=maxdiff([(d.get('details') or {}).get('ground_logits') for d in a['decision_trace']],
                                                             [(d.get('details') or {}).get('ground_logits') for d in b['decision_trace']]))
        rn = rows(H / armdir, want, 'understanding/active_decisions.jsonl'); ro = rows(ORIG / arm, want, 'understanding/active_decisions.jsonl')
        rec = dict(rows_new=len(rn), rows_orig=len(ro), same_keys=set(rn) == set(ro),
                   rows_match_decision_count=all(sum(1 for k in rn if k[0] == i) == new[i]['decision_count'] for i in want), fields_equal={}, points_max_abs_diff={})
        for fld in ('point_selected', 'native_candidate', 'native_n', 'selected_n', 'observed_frame_count', 'membership_sha', 'winner'):
            rec['fields_equal'][fld] = sum(rn[k].get(fld) == ro[k].get(fld) for k in rn if k in ro)
        for src in ('native_world', 'selected_world'):
            diffs = []
            for k in rn:
                if k not in ro: continue
                with np.load(rn[k]['points_path']) as zn, np.load(ro[k]['points_path']) as zo:
                    a, b = zn[src], zo[src]
                    diffs.append(float(np.abs(a - b).max()) if a.shape == b.shape and len(a) else (0.0 if a.shape == b.shape else float('inf')))
            rec['points_max_abs_diff'][src] = max(diffs) if diffs else None
            rec['points_identical_rows_' + src] = sum(x == 0.0 for x in diffs)
        sn = rows(H / armdir, want, 'semantic_scores_r1/state_scores.jsonl'); so = rows(ORIG / arm, want, 'semantic_scores_r1/state_scores.jsonl')
        sc = dict(states_new=len(sn), states_orig=len(so), same_states=set(sn) == set(so), equal={})
        for name, get in [('observed', lambda r: r['observed']), ('observed_instances', lambda r: r['observed_instances']),
                          ('success_0.1_deployed', lambda r: r['metrics']['0.1']['deployed']['success']),
                          ('success_0.1_native', lambda r: r['metrics']['0.1']['native']['success']),
                          ('counts_0.1_deployed', lambda r: r['metrics']['0.1']['deployed']['counts']),
                          ('purity_0.1_deployed', lambda r: r['metrics']['0.1']['deployed']['single_instance_purity'])]:
            sc['equal'][name] = sum(get(sn[k]) == get(so[k]) for k in sn if k in so)
        pn = {r['identity']: r for r in J(OUT / 'object_choice_review_r2/per_episode.json') if r['arm'] == arm}
        po = {r['identity']: r for r in J(ORIG / 'object_choice_review_r2/per_episode.json') if r['arm'] == arm and r['identity'] in want}
        sc['category_correct_0.1_new'] = {i[:12]: pn[i]['radii']['0.1']['deployed']['category_correct'] for i in sorted(want)}
        sc['category_correct_0.1_equal_to_orig'] = sum(pn[i]['radii']['0.1']['deployed']['category_correct'] == po[i]['radii']['0.1']['deployed']['category_correct'] for i in want)
        rep['arms'][arm] = dict(navigation=nav, recorder=rec, scoring=sc)
    rep['navigation_outcomes_and_actions_identical'] = all(all(v['scalars_equal'].values()) and v['actions_equal'] and v['step_dtg_equal'] and v['is_object_sequence_equal']
                                                           for a in rep['arms'].values() for v in a['navigation'].values())
    rep['pipeline_outputs'] = {p: (OUT / p).exists() for p in ('summary_r1/summary.json', 'object_choice_review_r2/summary.json', 'identity_match_r1/summary.json',
                                                               'object_choice_review_r2/bootstrap_audit.json')}
    out = OUT / 'smoke_report.json'; assert not out.exists(); out.write_text(json.dumps(rep, indent=2, default=str)); print(json.dumps(rep, indent=2, default=str))


if __name__ == '__main__':
    if sys.argv[1] == 'score': score(int(sys.argv[sys.argv.index('--gpu') + 1]))
    elif sys.argv[1] == 'compare': compare()
    else: raise SystemExit('usage: smoke_pipeline.py score --gpu G | compare')
