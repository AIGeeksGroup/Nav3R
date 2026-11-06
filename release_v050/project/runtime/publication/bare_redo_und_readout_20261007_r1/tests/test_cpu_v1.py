"""CPU tests of the read-out package (build-readout 2026-10-07).  Reads the route smoke run; writes only tests_out/.
T1 MapState is a verbatim copy of mh_replay_v3.MapState (source text of every method + vkeys)
T2 strict committed replay on the smoke inflow: M0 sha == recorded at every inflow decision; all 12 grid policies give the
   same per-decision sha as mh_replay_v3.MapState; p1v2_common.MapState (rollback heuristic) gives the same M0 / M5t09 sha
   with 0 rollbacks (heuristic never fires on committed-only inflow)
T3 negative controls of the sha check: dropped merge -> ReplayError (step gap); perturbed point -> sha mismatch; a duplicated
   merge is silently "rolled back" by the p1v2 heuristic but rejected by the strict replay
T4 rolled-back merges (synthetic tx sidecar): identical packages -> skipped, policy valid; diverged packages -> policy invalid
T5 purity rules == label v3 positives_by_rule on every smoke candidate
T6 statistics: sign-flip vs exact enumeration, bootstrap determinism, contrast bookkeeping
T7 components loader: OLD placeholder loads; TEMPLATE / drifted sha rejected
T8 R4 reader: orphan attempt rows ignored
"""
import ast, copy, glob, importlib.util, json, sys, textwrap
from pathlib import Path
import numpy as np

PKG = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(PKG))
import und_readout_common as U  # noqa: E402
import r6_stats_v1 as S  # noqa: E402

SMOKE = Path(__import__('os').environ.get('SMOKE', str(U.ROUTE / 'smoke_runs/smoke64_g6_lead1')))
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else PKG / 'tests_out'; OUT.mkdir(parents=True, exist_ok=True)
MH = U.R / 'publication/bare_memhorizon_20261001_r1/mh_replay_v3.py'
P1V2 = U.R / 'publication/bare_redo_p1_20261007_r1/p1v2_common.py'
report = {}


def load_isolated(name, path):
    saved_path, saved_env = list(sys.path), dict(__import__('os').environ)
    spec = importlib.util.spec_from_file_location(name, str(path)); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    sys.path[:] = saved_path
    import os
    for k in set(os.environ) - set(saved_env):
        del os.environ[k]
    return mod


def method_sources(path, cls):
    src = Path(path).read_text(); tree = ast.parse(src); out = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == cls:
            for f in node.body:
                if isinstance(f, ast.FunctionDef):
                    out[f.name] = textwrap.dedent(ast.get_source_segment(src, f))
        if isinstance(node, ast.FunctionDef) and node.name == 'vkeys':
            out['<vkeys>'] = ast.get_source_segment(src, node)
    return out


def smoke_inflows():
    files = sorted(glob.glob(str(SMOKE / 'clouds/inflow_*.npz')))
    return [(f, f.replace('/inflow_', '/inflowtx_')) for f in files]


# T1 -------------------------------------------------------------------------------------------------------------------
a = method_sources(MH, 'MapState'); b = method_sources(PKG / 'und_readout_common.py', 'MapState')
t1 = {m: a.get(m) == b.get(m) for m in U.MAPSTATE_VERBATIM_METHODS + ('<vkeys>',)}
report['T1_verbatim_mapstate'] = dict(ok=all(t1.values()), methods=t1, mh_replay_v3_sha256=U.sha256_file(MH))

# T2 -------------------------------------------------------------------------------------------------------------------
mh = load_isolated('mh_replay_v3_iso', MH)
p1v2 = load_isolated('p1v2_common_iso', P1V2)
pols = dict(mh.POLICIES)
mine = {k: U.MapState(dict(v)) for k, v in pols.items()}; theirs = {k: mh.MapState(dict(v)) for k, v in pols.items()}
pv = {k: p1v2.MapState(dict(p1v2.POLICIES[k])) for k in ('M0', 'M5t09')}
t2 = dict(decisions=0, m0_sha_ok=0, grid_equal=0, p1v2_equal=0, p1v2_rollbacks=None)
invalid = {}
for fi, ft in smoke_inflows():
    z = dict(np.load(fi)); t = dict(np.load(ft))
    res = U.commit_inflow(mine, 'M0', z, t, invalid)
    steps = z['update_steps']; counts = z['update_counts']; off = np.concatenate([[0], np.cumsum(counts)])
    for u in range(len(steps)):
        for st in theirs.values():
            st.merge(z['points'][off[u]:off[u + 1]], z['colors'][off[u]:off[u + 1]], z['confidence'][off[u]:off[u + 1]], z['update_poses'][u])
    p1v2.apply_inflow(pv, z)
    t2['decisions'] += 1; t2['m0_sha_ok'] += int(res['ref_sha_ok'] and res['ref_count_ok'])
    t2['grid_equal'] += int(all(mine[k].sha() == theirs[k].sha() for k in pols))
    t2['p1v2_equal'] += int(pv['M0'].sha() == mine['M0'].sha() and pv['M5t09'].sha() == mine['M5t09'].sha())
t2['p1v2_rollbacks'] = {k: v.n_rollbacks for k, v in pv.items()}
t2['invalid'] = invalid
t2['ok'] = t2['decisions'] > 0 and t2['m0_sha_ok'] == t2['grid_equal'] == t2['p1v2_equal'] == t2['decisions'] and not any(t2['p1v2_rollbacks'].values()) and not invalid
report['T2_strict_replay_smoke'] = t2

# T3 -------------------------------------------------------------------------------------------------------------------
fi, ft = smoke_inflows()[0]
z = dict(np.load(fi)); t = dict(np.load(ft))
t3 = {}
# (a) dropped first merge
zd = dict(z); n0 = int(z['update_counts'][0])
zd.update(update_steps=z['update_steps'][1:], update_counts=z['update_counts'][1:], update_poses=z['update_poses'][1:], points=z['points'][n0:], colors=z['colors'][n0:], confidence=z['confidence'][n0:])
td = dict(t); td['committed_update_count'] = np.array(len(zd['update_steps'])); td['tx_buf_end'] = t['tx_buf_end'].copy(); td['tx_buf_end'][-1] -= 1
try:
    U.commit_inflow({'M0': U.MapState(dict(name='M0', kind='lru', cap=131072))}, 'M0', zd, td, {}); t3['dropped_merge_detected'] = False
except U.ReplayError as e:
    t3['dropped_merge_detected'] = True; t3['dropped_merge_error'] = str(e)[:120]
# (b) perturbed point
zp = dict(z); zp['points'] = z['points'].copy(); zp['points'][len(zp['points']) // 2] += np.float32(0.5)
r = U.commit_inflow({'M0': U.MapState(dict(name='M0', kind='lru', cap=131072))}, 'M0', zp, t, {})
t3['perturbed_point_detected'] = not r['ref_sha_ok']
# (c) duplicated merge (old-recorder style): p1v2 heuristic silently undoes it, strict replay refuses
k = 1
zdup = dict(z); s0, s1 = int(np.sum(z['update_counts'][:k])), int(np.sum(z['update_counts'][:k + 1]))
zdup.update(update_steps=np.insert(z['update_steps'], k + 1, z['update_steps'][k]), update_counts=np.insert(z['update_counts'], k + 1, z['update_counts'][k]),
            update_poses=np.insert(z['update_poses'], k + 1, z['update_poses'][k], axis=0), points=np.concatenate([z['points'][:s1], z['points'][s0:s1], z['points'][s1:]]),
            colors=np.concatenate([z['colors'][:s1], z['colors'][s0:s1], z['colors'][s1:]]), confidence=np.concatenate([z['confidence'][:s1], z['confidence'][s0:s1], z['confidence'][s1:]]))
# NB: update_steps of the duplicate = the original step + 1 would be a fresh merge; a duplicate with the SAME step is what a
# rolled-back merge looked like in the old recorder -> heuristic fires; the strict replay must refuse it
zdup['update_steps'] = np.concatenate([z['update_steps'][:k + 1], [z['update_steps'][k]], z['update_steps'][k + 1:]])
tdup = dict(t); tdup['committed_update_count'] = np.array(len(zdup['update_steps'])); tdup['tx_buf_end'] = t['tx_buf_end'].copy(); tdup['tx_buf_end'][-1] += 1
pvd = {'M0': p1v2.MapState(dict(p1v2.POLICIES['M0']))}
try:
    p1v2.apply_inflow(pvd, zdup); t3['p1v2_heuristic_silent'] = pvd['M0'].n_rollbacks > 0
except RuntimeError as e:
    t3['p1v2_heuristic_silent'] = False; t3['p1v2_error'] = str(e)[:120]
try:
    U.commit_inflow({'M0': U.MapState(dict(name='M0', kind='lru', cap=131072))}, 'M0', zdup, tdup, {}); t3['strict_rejects_duplicate'] = False
except U.ReplayError as e:
    t3['strict_rejects_duplicate'] = True
t3['ok'] = t3['dropped_merge_detected'] and t3['perturbed_point_detected'] and t3['strict_rejects_duplicate']
report['T3_negative_controls'] = t3

# T4 -------------------------------------------------------------------------------------------------------------------
def synth_tx(z, rb_pos, rb_merge):
    """committed z + one rolled-back merge (inputs of committed merge rb_merge) inserted after rb_pos committed merges."""
    n = len(z['update_steps']); c = z['update_counts']; off = np.concatenate([[0], np.cumsum(c)])
    step_rb = int(z['update_steps'][0]) + rb_pos
    tx_start = list(range(n)) ; tx_end = [i + 1 for i in range(n)]
    tx_start.insert(rb_pos, rb_pos); tx_end.insert(rb_pos, rb_pos)
    rolled = [False] * n; rolled.insert(rb_pos, True)
    stepb = [int(s) for s in z['update_steps']]; stepb.insert(rb_pos, step_rb)
    sl = slice(int(off[rb_merge]), int(off[rb_merge + 1]))
    return dict(committed_update_count=np.array(n), tx_step_before=np.array(stepb), tx_count_before=np.zeros(n + 1, np.int64), tx_buf_start=np.array(tx_start),
                tx_buf_end=np.array(tx_end), tx_rolled_back=np.array(rolled), tx_n_dropped=np.array([int(x) for x in rolled]), rb_tx_index=np.array([rb_pos]),
                rb_steps=np.array([step_rb]), rb_counts=np.array([int(c[rb_merge])]), rb_points=z['points'][sl], rb_colors=z['colors'][sl], rb_confidence=z['confidence'][sl],
                rb_poses=z['update_poses'][rb_merge:rb_merge + 1])


t4 = {}
tsyn = synth_tx(z, 1, 1)
U.check_tx(z, tsyn)
st = {'M0': U.MapState(dict(name='M0', kind='lru', cap=131072)), 'M5t09': U.MapState(dict(name='M5t09', kind='protect', cap=131072, tau_keep=0.9, budget=16384))}
inv = {}; r = U.commit_inflow(st, 'M0', z, tsyn, inv)
t4['identical_maps_skip'] = dict(rolled_back=r['rolled_back_merges'], invalid=dict(inv), same_sha=st['M0'].sha() == st['M5t09'].sha(), m0_sha_ok=r['ref_sha_ok'])
# diverged: adopted with a tiny cap (evicts from the first merge on) -> rollback outcome policy-dependent -> invalid
st = {'M0': U.MapState(dict(name='M0', kind='lru', cap=131072)), 'X': U.MapState(dict(name='X', kind='lru', cap=1000))}
inv = {}; r = U.commit_inflow(st, 'M0', z, synth_tx(z, 2, 1), inv)
t4['diverged_maps_invalid'] = dict(invalid=dict(inv), policy_dependent=r['policy_dependent'], m0_sha_ok=r['ref_sha_ok'])
t4['ok'] = (t4['identical_maps_skip']['rolled_back'] == 1 and not t4['identical_maps_skip']['invalid'] and t4['identical_maps_skip']['same_sha']
            and t4['identical_maps_skip']['m0_sha_ok'] and 'X' in t4['diverged_maps_invalid']['invalid'] and t4['diverged_maps_invalid']['m0_sha_ok'])
report['T4_rolled_back_merges'] = t4

# T5 -------------------------------------------------------------------------------------------------------------------
t5 = dict(candidates=0, mismatch=0)
for f in sorted(glob.glob(str(U.resolve_subdir(SMOKE, None, 'semantic_evaluation*', 'evaluation_complete.json') / '*_*.json'))):
    if f.endswith('evaluation_complete.json') or f.endswith('sensor_audits.json'):
        continue
    lab = json.loads(Path(f).read_text())
    for s in lab['candidate_target_shares']:
        st_ = dict(n=s['total_support'], single=s['target_single_max'], any=s['target_any'])
        mine_ = dict(single_gt_050=U.PROPOSAL_RULES['single_gt_050'](st_, U.MIN_SUPPORT), any_ge_060=U.PROPOSAL_RULES['any_ge_060'](st_, U.MIN_SUPPORT),
                     any_ge_050=U.PROPOSAL_RULES['any_ge_050_nomin'](st_, U.MIN_SUPPORT) and st_['n'] >= U.MIN_SUPPORT)
        for k, v in mine_.items():
            t5['candidates'] += 1; t5['mismatch'] += int(v != (s['index'] in lab['positives_by_rule'][k]))
    # histogram helper
    for c in lab['candidates'][:20]:
        h = dict(n=c['total_support'], gt=dict(ids=[int(k) for k in c['instance_counts']], counts=list(c['instance_counts'].values())))
        st2 = U.prop_stats(h, lab['official_target_instance_ids'])
        s = lab['candidate_target_shares'][c['index']]
        t5['mismatch'] += int(st2['single'] != s['target_single_max'] or st2['any'] != s['target_any'])
t5['ok'] = t5['candidates'] > 0 and t5['mismatch'] == 0
report['T5_purity_rules'] = t5

# T6 -------------------------------------------------------------------------------------------------------------------
rng = np.random.default_rng(1)
pairs = [(f's{i % 10}', int(v)) for i, v in enumerate(rng.choice([-1, 0, 0, 0, 1, 1], 300))]
p_mc = S.sign_flip_p(pairs, 200000); p_ex = S.sign_flip_exact(pairs)
ci1 = S.boot_ci(pairs, 10000); ci2 = S.boot_ci(pairs, 10000)
rows = []
for i, (sc, v) in enumerate(pairs):
    rows.append(dict(key=f'k{i}', identity=f'e{i // 3}', scene=sc, subset='e7x', decision=i % 7, p1_exclusion={'M0': None, 'M5t09': None if i % 50 else 'gt_missing'},
                     rules={U.PRIMARY_RULE: {'observed': True, 'id_ok': v < 0, 'idP1_ok[M5t09]': v > 0}}))
c = S.contrast(rows, subset='e7x', rule=U.PRIMARY_RULE, a='idP1_ok[M5t09]', b='id_ok', need=('M5t09',), boot=2000, flips=20000)
t6 = dict(p_mc=p_mc, p_exact=p_ex, ci_repeat_equal=ci1 == ci2, ci=ci1, contrast_n=c['n_states'], contrast_excluded=c['excluded_states'],
          contrast_est=c['est_pp'], expected_est=100 * float(np.mean([v for i, (_, v) in enumerate(pairs) if i % 50])))
t6['ok'] = abs(p_mc - p_ex) < 0.005 and ci1 == ci2 and c['n_states'] == 294 and c['excluded_states'] == {'gt_missing': 6} and abs(c['est_pp'] - t6['expected_est']) < 1e-9
report['T6_statistics'] = t6

# T7 -------------------------------------------------------------------------------------------------------------------
t7 = {}
comp = U.load_components(PKG / 'components_OLD_PLACEHOLDER.json'); t7['old_loads'] = comp['status'] == U.STATUS_OLD and len(comp['_checked_pins']) >= 15
t7['n_pins'] = len(comp['_checked_pins'])
try:
    U.load_components(PKG / 'components_TEMPLATE.json'); t7['template_rejected'] = False
except RuntimeError as e:
    t7['template_rejected'] = True; t7['template_error'] = str(e)[:100]
bad = json.loads((PKG / 'components_OLD_PLACEHOLDER.json').read_text()); bad['p1']['verifier_checkpoint']['sha256'] = '0' * 64
(OUT / 'components_drift_test.json').write_text(json.dumps(bad))
try:
    U.load_components(OUT / 'components_drift_test.json'); t7['drift_rejected'] = False
except RuntimeError as e:
    t7['drift_rejected'] = 'drifted' in str(e)
bad2 = json.loads((PKG / 'components_OLD_PLACEHOLDER.json').read_text()); bad2['p1']['platt']['a'] = 0.36
(OUT / 'components_platt_test.json').write_text(json.dumps(bad2))
try:
    U.load_components(OUT / 'components_platt_test.json'); t7['platt_mismatch_rejected'] = False
except AssertionError:
    t7['platt_mismatch_rejected'] = True
t7['ok'] = t7['old_loads'] and t7['template_rejected'] and t7['drift_rejected'] and t7['platt_mismatch_rejected']
report['T7_components'] = t7

# T8 -------------------------------------------------------------------------------------------------------------------
d = OUT / 'r4_reader_test'; d.mkdir(exist_ok=True)
rows8 = [dict(kind='slot', attempt='a1', identity='X', decision=0, policy='M0'), dict(kind='slot', attempt='a2', identity='X', decision=0, policy='M0'),
         dict(kind='episode', attempt='a2', identity='X', m0_ok=True)]
(d / 'rows_shard00.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows8))
eps, slot, orphan, _ = U.load_r4(d)
report['T8_r4_reader'] = dict(ok=orphan == 1 and slot[('X', 0, 'M0')]['attempt'] == 'a2', orphan=orphan)

report['all_ok'] = all(v['ok'] for k, v in report.items() if isinstance(v, dict) and 'ok' in v)
(OUT / 'test_cpu_report.json').write_text(json.dumps(report, indent=1, default=str))
print(json.dumps({k: (v['ok'] if isinstance(v, dict) and 'ok' in v else v) for k, v in report.items()}))
sys.exit(0 if report['all_ok'] else 1)
