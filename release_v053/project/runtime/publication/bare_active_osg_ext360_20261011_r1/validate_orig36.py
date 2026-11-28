"""EXT360 validation (new file): run the patched scoring chain on the ORIGINAL 36-episode data, read-only from
bare_active_osg_e1p1_20261011_r1, writing only into validation_orig36/ of this package, and require exact equality
with the original outputs (with one episode per scene the scene-cluster bootstrap is the original row bootstrap).
Interpreters as in the original: score_active with habitat39 python, the rest with the mtu3d python."""
import json, os, subprocess, sys
from collections import Counter
from pathlib import Path

H = Path(__file__).resolve().parent; PUB = H.parent; R = PUB.parent
ORIG = PUB / 'bare_active_osg_e1p1_20261011_r1'
PY = R / 'physbench_envs/envs/physbench-objectnav-habitat39/bin/python'
WRK = R / 'physbench_envs/envs/physbench-objectnav-mtu3d/bin/python'
V = H / 'validation_orig36'


def J(p): return json.loads(Path(p).read_text())


def run_chain():
    assert not V.exists(); V.mkdir()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
    common = ['--data-root', str(ORIG), '--selection', str(ORIG / 'selection36.json'), '--expect', '36']
    steps = [('aggregate.log', [str(PY), str(H / 'score_active.py'), 'aggregate', '--out', str(V)] + common),
             ('object_choice.log', [str(WRK), str(H / 'object_choice_review_r2.py'), '--summary', str(V / 'summary_r1'), '--out', str(V), '--scenes', '36'] + common),
             ('identity.log', [str(WRK), str(H / 'score_identity_r1.py'), '--summary', str(V / 'summary_r1'), '--out', str(V)] + common),
             ('bootstrap_audit.log', [str(WRK), str(H / 'test_metric_revision_r2.py'), '--out', str(V), '--selection', str(ORIG / 'selection36.json'),
                                      '--expect', '36', '--scenes', '36'])]
    for name, cmd in steps:
        with (V / name).open('x') as f:
            r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=str(H))
        assert r.returncode == 0, (name, (V / name).read_text()[-4000:])


def keyed(rows, key):
    out = {}
    for r in rows:
        k = key(r); assert k not in out; out[k] = r
    return out


def compare():
    rep = dict(mismatches=[])
    def check(name, a, b):
        ok = a == b; rep[name] = ok
        if not ok: rep['mismatches'].append(name)
        return ok
    # 1. score_active aggregate
    sn, so = J(V / 'summary_r1/summary.json'), J(ORIG / 'summary_r1/summary.json')
    check('score_active.radii_exact', sn['radii'], so['radii'])
    check('score_active.observed_rate_exact', sn['observed_rate'], so['observed_rate'])
    check('score_active.observed_conditional_success_exact', sn['observed_conditional_success'], so['observed_conditional_success'])
    ln = Counter(json.dumps(json.loads(l), sort_keys=True) for l in (V / 'summary_r1/all_state_scores.jsonl').read_text().splitlines())
    lo = Counter(json.dumps(json.loads(l), sort_keys=True) for l in (ORIG / 'summary_r1/all_state_scores.jsonl').read_text().splitlines())
    check('score_active.all_state_scores_multiset_exact', ln, lo); rep['state_rows'] = sum(ln.values())
    p = sn['radii']['0.1']['success']
    rep['primary_osg_10cm'] = dict(baseline=round(p['baseline'] * 36), point=round(p['point'] * 36), difference=p['difference'], ci95=p['ci95'])
    check('primary_osg_10cm_is_24_vs_21', (rep['primary_osg_10cm']['baseline'], rep['primary_osg_10cm']['point']), (24, 21))
    rep['strict_dominant_instance_observed'] = {r: {k: v[k] for k in ('baseline_successes', 'point_successes', 'original_gate_successes', 'ci95')}
                                                for r, v in sn['strict_dominant_instance_observed'].items()}
    st = sn['strict_dominant_instance_observed']['0.1']
    check('strict_gate_10cm_unchanged_24_vs_21', (st['baseline_successes'], st['point_successes']), (24, 21))
    # 2. object choice (category dominance)
    on, oo = J(V / 'object_choice_review_r2/summary.json'), J(ORIG / 'object_choice_review_r2/summary.json')
    check('object_choice.radii_exact', on['radii'], oo['radii'])
    check('object_choice.same_state_exact', on['same_state'], oo['same_state'])
    pn = keyed(J(V / 'object_choice_review_r2/per_episode.json'), lambda r: (r['arm'], r['identity']))
    po = keyed(J(ORIG / 'object_choice_review_r2/per_episode.json'), lambda r: (r['arm'], r['identity']))
    check('object_choice.per_episode_exact', pn, po)
    check('object_choice.taxonomy_exact', J(V / 'object_choice_review_r2/taxonomy.json')['raw_to_task_category'],
          J(ORIG / 'object_choice_review_r2/taxonomy.json')['raw_to_task_category'])
    check('object_choice.independent_audit_passed', J(V / 'object_choice_review_r2/independent_audit.json')['passed'], True)
    c = on['radii']['0.1']['category_correct']
    rep['category_dominance_10cm'] = dict(baseline=round(c['baseline'] * 36), point=round(c['point'] * 36), difference=c['difference'], ci95=c['ci95'],
                                          rescue=c['rescue'], harm=c['harm'])
    check('category_dominance_10cm_is_26_vs_27', (rep['category_dominance_10cm']['baseline'], rep['category_dominance_10cm']['point']), (26, 27))
    check('category_dominance_10cm_ci_is_-5.56_+11.11', [round(100 * x, 2) for x in c['ci95']], [-5.56, 11.11])
    rep['by_category_0.1_category_correct'] = on.get('by_category_0.1_category_correct')
    # 3. identity match
    inn, io = J(V / 'identity_match_r1/summary.json'), J(ORIG / 'identity_match_r1/summary.json')
    check('identity.radii_exact', inn['radii'], io['radii'])
    check('identity.same_state_exact', inn['same_state'], io['same_state'])
    check('identity.per_episode_exact', keyed(J(V / 'identity_match_r1/per_episode.json'), lambda r: (r['arm'], r['identity'])),
          keyed(J(ORIG / 'identity_match_r1/per_episode.json'), lambda r: (r['arm'], r['identity'])))
    rep['identity_0.5m'] = {k: inn['radii']['0.5'][k] for k in ('baseline', 'point', 'difference', 'ci95')}
    # 4. independent bootstrap audit
    ba = J(V / 'object_choice_review_r2/bootstrap_audit.json')
    check('bootstrap_audit_passed', (ba['passed'], ba['independent_bootstrap_checks']), (True, 6))
    rep['all_exact'] = not rep['mismatches']
    return rep


if __name__ == '__main__':
    if len(sys.argv) < 2 or sys.argv[1] != 'compare-only':
        run_chain()
    rep = compare(); out = V / 'validation_report.json'; assert not out.exists()
    out.write_text(json.dumps(rep, indent=2)); print(json.dumps(rep, indent=2))
    sys.exit(0 if rep['all_exact'] else 1)
