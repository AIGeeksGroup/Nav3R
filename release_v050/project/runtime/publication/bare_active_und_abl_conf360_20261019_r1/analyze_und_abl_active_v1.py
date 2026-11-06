"""UND-ABL CONF360 analysis (PREREG_UND_ABLATIONS_ZH.md sections 4-5, experiment B).  Read-only on score files.
The CONF360 analysis functions (load, v_ref, v_orig, design, stat, ci_scene, flip) are IMPORTED verbatim from
active_redesign_20261012/analyze_active_ref_v1.py (sha 9e5ee745, pinned); arm pairs are fed to design() by relabelling the two sides
('E1' := comparator A, 'e1p1' := comparator B, difference = B - A):
  * Nav3R - X : A = X route, B = e1p1 (Nav3R) route  (X-last / X-all / X-last-uncond; same-state modes do not involve X);
  * X - MTU3D : A = E1 route, B = X route            (all modes; S-last / S-all = MTU3D native vs X readout on the X route).
PRIMARY: ref.category.overlap @ 0.1, X-last, pairs whose last states are both visible_ref; scene bootstrap default_rng(42) 10000;
scene sign-flip 200000 seed 20261007 (unchanged).  SECONDARIES: the CONF360 list (ref category precision/recall, instance overlap,
0.05/0.15 m, X-all, X-last-uncond, S-last/S-all for X - MTU3D, orig f1/precision/recall/success).
WS: per episode the mean over the donors (ws1/2/3) whose last state is visible; an episode enters if the other side is visible
and >= 1 donor is visible (X-all: donors with >= 1 visible state; X-last-uncond: mean over all donors).  design_ws() reduces to
design() exactly for one donor (self-tested).  Single donors are reported as secondaries.
COORD / PTV3Z: not run (equal to MTU3D by construction: no proposal at any decision in the navigation ablation); Nav3R - X :=
the Nav3R - MTU3D test, X - MTU3D := 0.  The construction claim is re-checked on the navigation-ablation audits of the 360 identities.
Holm over the 7 primaries Nav3R - X (RAW, WS mean, COORD, NOGATE, PTV3Z, FSHUF, EVERY) on the sign-flip p values.
Self-test: the published CONF360 primary and every secondary are reproduced exactly from bare_active_osg_conf360_20261012_r1/ref_scores_r1.
Usage: analyze_und_abl_active_v1.py OUT_JSON [--scores DIR] [--expect-pairs 360] [--allow-partial] [--arm-prefix smoke_] [--self-test-only]"""
import collections, glob, hashlib, importlib.util, json, os, sys
from pathlib import Path
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '8')   # shared machine: bounded BLAS threads (self-test confirms exact reproduction)
import numpy as np  # noqa: E402

sys.dont_write_bytecode = True
H = Path(__file__).resolve().parent; PUB = H.parent
A_PATH = PUB / 'active_redesign_20261012' / 'analyze_active_ref_v1.py'; A_SHA = '9e5ee745c88d5e1ca67e197ea82295ecb60829a56711aadcc28b2c6d939c1536'
CONF = PUB / 'bare_active_osg_conf360_20261012_r1'; CONF_SCORES = CONF / 'ref_scores_r1'
CONF_JSON = CONF / 'ANALYSIS_CONF360_PRIMARY.json'; CONF_JSON_SHA = '58bfd82ba69f607e78ec8d355a8bcebd9caa0cee3a79c9b1bee4b20a17b5a20f'
NAVABL = PUB / 'bare_paper_ablations_20261012_r2'
ARMS = ('abl_raw', 'abl_ws1', 'abl_ws2', 'abl_ws3', 'abl_nogate', 'abl_fshuf', 'abl_everyobs'); WS = ('abl_ws1', 'abl_ws2', 'abl_ws3')
PRIMARIES = (('RAW', 'abl_raw'), ('WS', 'ws_mean'), ('COORD', 'abl_coord'), ('NOGATE', 'abl_nogate'), ('PTV3Z', 'abl_ptv3zero'),
             ('FSHUF', 'abl_fshuf'), ('EVERY', 'abl_everyobs'))
BY_CONSTRUCTION = ('abl_coord', 'abl_ptv3zero')
SCOPES = (('category', 'overlap'), ('category', 'precision'), ('category', 'recall'), ('instance', 'overlap'))
RADII = ('0.05', '0.1', '0.15')


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_A():
    assert sha(A_PATH) == A_SHA, 'analyze_active_ref_v1.py changed'
    spec = importlib.util.spec_from_file_location('_analyze_active_ref_v1_readonly', A_PATH); m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m); return m


A = load_A()


def relabel(by, a_arm, b_arm, ids):
    out = {}
    for i in ids:
        out[('E1', i)] = by[(a_arm, i)]; out[('e1p1', i)] = by[(b_arm, i)]
    return out


def getter_ref(scope, key, rad): return lambda r, w, s=scope, k=key, rr=rad: A.v_ref(r, w, s, k, rr)


def getter_orig(key): return lambda r, w, k=key: A.v_orig(r, w, k, '0.1')


VISR = lambda r: r['visible_ref']
VISO = lambda r: r['observed']


def pair_design(by, ids, scene, a_arm, b_arm, getter, vis, mode):
    """the verbatim CONF360 design() with comparator A as 'E1' and comparator B as 'e1p1' (difference = B - A)"""
    return A.design(relabel(by, a_arm, b_arm, ids), ids, scene, getter, vis, mode)


def side_value(by, arms, i, getter, vis, mode):
    vals = []
    for arm in arms:
        rows = [r for r in by[(arm, i)] if mode == 'X-all' or r['last_natural_decision']]
        if mode == 'X-last-uncond':
            vals.append(np.mean([getter(r, 'deployed') if vis(r) else 0. for r in rows]))
        else:
            rows = [r for r in rows if vis(r)]
            if rows: vals.append(np.mean([getter(r, 'deployed') for r in rows]))
    return float(np.mean(vals)) if vals else None


def design_ws(by, ids, scene, a_arms, b_arms, getter, vis, mode):
    """design() with each side the mean over its arms that have a value (WS donors); identical to design() for single arms"""
    assert mode in ('X-last', 'X-all', 'X-last-uncond')
    out = []
    for i in ids:
        fa = side_value(by, a_arms, i, getter, vis, mode); fb = side_value(by, b_arms, i, getter, vis, mode)
        if fa is None or fb is None: continue
        out.append((scene[i], fa, fb))
    return A.stat(out)


def conf360_secondaries(design_fn):
    """the CONF360 secondary list (analyze_active_ref_v1.main), generated through design_fn(getter, vis, mode)"""
    res = {}
    for rad in RADII:
        for scope, key in SCOPES:
            for mode in ('X-last', 'X-all', 'S-last', 'S-all', 'X-last-uncond'):
                if (rad, scope, key, mode) == ('0.1', 'category', 'overlap', 'X-last'): continue
                v = design_fn(getter_ref(scope, key, rad), VISR, mode)
                if v is not None: res[f'ref.{scope}.{key}@{rad}/{mode}'] = v
    for key in ('f1', 'precision', 'recall', 'success'):
        for mode in ('X-last', 'S-last'):
            v = design_fn(getter_orig(key), VISO, mode)
            if v is not None: res[f'orig.{key}@0.1/{mode}'] = v
    return res


def compare(by, ids, scene, a, b, same_state_ok):
    """primary + secondaries for B - A; a / b are arm names or tuples of WS donors"""
    multi = isinstance(a, tuple) or isinstance(b, tuple)
    def fn(getter, vis, mode):
        if mode.startswith('S-'):
            if not same_state_ok or multi: return None
            return pair_design(by, ids, scene, a, b, getter, vis, mode)
        if multi:
            return design_ws(by, ids, scene, a if isinstance(a, tuple) else (a,), b if isinstance(b, tuple) else (b,), getter, vis, mode)
        return pair_design(by, ids, scene, a, b, getter, vis, mode)
    return dict(primary=fn(getter_ref('category', 'overlap', '0.1'), VISR, 'X-last'), secondary=conf360_secondaries(fn))


def holm(ps):
    items = sorted(ps.items(), key=lambda kv: (kv[1], kv[0])); m = len(items); adj = {}; run = 0.0
    for k, (lab, p) in enumerate(items):
        run = max(run, min(1.0, (m - k) * p)); adj[lab] = run
    return adj


def load_scores(d, prefix=''):
    by = A.load(d)
    if prefix:
        by = {((a[len(prefix):] if a.startswith(prefix) else a), i): v for (a, i), v in by.items()}
    return by


def descriptives(by, arm, ids):
    rows = [r for i in ids for r in by.get((arm, i), [])]
    last = [r for r in rows if r['last_natural_decision']]
    return dict(identities=len({r['identity'] for r in rows}), scored_states=len(rows), point_selected_states=sum(r['point_selected'] for r in rows),
                episodes_with_point_selected_state=len({r['identity'] for r in rows if r['point_selected']}),
                last_states_point_selected=sum(r['point_selected'] for r in last), last_states_visible_ref=sum(r['visible_ref'] for r in last),
                visible_states=sum(r['visible_ref'] for r in rows))


def nav_construction_check(ids):
    """COORD / PTV3Z: P1 insertions and reasons on the navigation-ablation audits restricted to the CONF360 identities (read-only)"""
    want = set(ids); out = {}
    for arm in BY_CONSTRUCTION:
        reasons = collections.Counter(); ins = 0; seen = set(); dec = 0
        for f in sorted(glob.glob(str(NAVABL / 'runs' / (arm + '_chunk*') / 'actual_execution_audit.jsonl'))):
            for l in open(f):
                if not l.endswith('\n'): continue
                x = json.loads(l)
                if x['identity_sha256'] not in want: continue
                seen.add(x['identity_sha256']); dec += 1; ins += bool(x['p1_proposal_inserted']); reasons[x.get('p1_reason')] += 1
        out[arm] = dict(identities_covered=len(seen), decisions=dec, p1_insertions=ins, p1_reasons=dict(reasons),
                        equal_to_mtu3d_by_construction=(ins == 0 and len(seen) == len(want)))
    return out


def self_test(by_conf):
    ref = json.loads(CONF_JSON.read_text()); assert sha(CONF_JSON) == CONF_JSON_SHA
    ids = sorted({i for a, i in by_conf if a == 'E1'} & {i for a, i in by_conf if a == 'e1p1'})
    scene = {i: by_conf[('E1', i)][0]['scene'] for i in ids}
    prim = A.design(by_conf, ids, scene, getter_ref('category', 'overlap', '0.1'), VISR, 'X-last')
    sec = {}
    for rad in RADII:
        for scope, key in SCOPES:
            for mode in ('X-last', 'X-all', 'S-last', 'S-all', 'X-last-uncond'):
                if (rad, scope, key, mode) == ('0.1', 'category', 'overlap', 'X-last'): continue
                sec[f'ref.{scope}.{key}@{rad}/{mode}'] = A.design(by_conf, ids, scene, getter_ref(scope, key, rad), VISR, mode)
    for key in ('f1', 'precision', 'recall', 'success'):
        for mode in ('X-last', 'S-last'):
            sec[f'orig.{key}@0.1/{mode}'] = A.design(by_conf, ids, scene, getter_orig(key), VISO, mode)
    exact_primary = json.loads(json.dumps(prim)) == ref['primary']
    exact_secondary = json.loads(json.dumps(sec)) == ref['secondary']
    # the generalised paths reproduce the verbatim design() exactly
    via_compare = compare(by_conf, ids, scene, 'E1', 'e1p1', True)
    exact_compare = json.loads(json.dumps(via_compare['primary'])) == ref['primary'] and json.loads(json.dumps(via_compare['secondary'])) == ref['secondary']
    exact_ws_single = all(json.loads(json.dumps(design_ws(by_conf, ids, scene, ('E1',), ('e1p1',), getter_ref(s, k, r), VISR, m))) ==
                          json.loads(json.dumps(A.design(by_conf, ids, scene, getter_ref(s, k, r), VISR, m)))
                          for m in ('X-last', 'X-all', 'X-last-uncond') for (s, k) in SCOPES[:2] for r in ('0.1', '0.05'))
    by2 = dict(by_conf); by2.update({('E1b', i): by_conf[('E1', i)] for i in ids})   # WS mean of identical donors == single donor
    exact_ws_dup = json.loads(json.dumps(design_ws(by2, ids, scene, ('E1', 'E1b'), ('e1p1',), getter_ref('category', 'overlap', '0.1'), VISR, 'X-last'))) == ref['primary']
    assert holm({'a': .125, 'b': .25, 'c': .5, 'd': .0625}) == {'d': .25, 'a': .375, 'b': .5, 'c': .5}
    ok = exact_primary and exact_secondary and exact_compare and exact_ws_single and exact_ws_dup
    p = ref['primary']
    return dict(passed=bool(ok), reproduced_primary=dict(n=prim['n'], difference_pp=round(100 * prim['difference'], 2), ci95_pp=[round(100 * x, 2) for x in prim['ci95']],
                signflip_p=prim['signflip_p']), published_primary=dict(n=p['n'], difference_pp=round(100 * p['difference'], 2), ci95_pp=[round(100 * x, 2) for x in p['ci95']]),
                exact_primary=exact_primary, exact_all_secondaries=exact_secondary, n_secondaries=len(sec), exact_via_relabel_compare=exact_compare,
                exact_ws_single_donor=bool(exact_ws_single), exact_ws_duplicate_donors=exact_ws_dup, holm_test=True)


def main():
    argv = sys.argv[1:]; out = Path(argv[0]).resolve()
    assert str(out).startswith(str(H) + '/') and not out.exists(), out
    opt = lambda k, d=None: argv[argv.index(k) + 1] if k in argv else d
    by_conf = A.load(str(CONF_SCORES)); st = self_test(by_conf)
    assert st['passed'], st
    res = dict(schema='nav3r-und-abl-active-analysis/v1', analysis_sha256=sha(__file__), imported=str(A_PATH), imported_sha256=A_SHA, self_test=st)
    if '--self-test-only' in argv:
        out.write_text(json.dumps(res, indent=1)); print(json.dumps(st)); return
    sdir = opt('--scores', str(H / 'ref_scores')); prefix = opt('--arm-prefix', '')
    by_abl = load_scores(sdir, prefix); arms = sorted({a for a, i in by_abl}); assert set(arms) <= set(ARMS), arms
    by = dict(by_conf); by.update(by_abl)
    base_ids = sorted({i for a, i in by_conf if a == 'E1'} & {i for a, i in by_conf if a == 'e1p1'})
    scene = {i: by_conf[('E1', i)][0]['scene'] for i in base_ids}
    partial = '--allow-partial' in argv; exp = int(opt('--expect-pairs', '0'))
    res.update(scores_dir=sdir, arm_prefix=prefix, interim_or_partial=partial, arms_present=arms, comparisons={}, descriptives={})
    for arm in ARMS:
        ids = sorted({i for a, i in by_abl if a == arm} & set(base_ids))
        if not ids:
            assert partial, ('arm missing', arm); continue
        if exp: assert len(ids) == exp, (arm, len(ids))
        if not partial: assert len(ids) == len(base_ids) == 360, (arm, len(ids))
        res['comparisons'][arm] = dict(pairs=len(ids), nav3r_minus_x=compare(by, ids, scene, arm, 'e1p1', False), x_minus_mtu3d=compare(by, ids, scene, 'E1', arm, True))
        res['descriptives'][arm] = descriptives(by, arm, ids)
    for b in ('E1', 'e1p1'):
        res['descriptives'][b] = descriptives(by, b, base_ids)
    present_ws = tuple(a for a in WS if a in arms)
    if present_ws:
        ids = sorted(set.intersection(*[{i for a, i in by_abl if a == w} for w in present_ws]) & set(base_ids))
        if not partial: assert present_ws == WS and len(ids) == 360
        res['comparisons']['ws_mean'] = dict(pairs=len(ids), donors=list(present_ws), nav3r_minus_x=compare(by, ids, scene, present_ws, 'e1p1', False),
                                             x_minus_mtu3d=compare(by, ids, scene, 'E1', present_ws, False))
    nm = compare(by, base_ids, scene, 'E1', 'e1p1', True)
    zero = dict(n=nm['primary']['n'], difference=0.0, ci95=[0.0, 0.0], signflip_p=1.0, by_construction=True)
    res['nav_construction_check'] = nav_construction_check(base_ids)
    for arm in BY_CONSTRUCTION:
        res['comparisons'][arm] = dict(pairs=len(base_ids), by_construction='equal to MTU3D (E1) by construction: not run; Nav3R - X := Nav3R - MTU3D, X - MTU3D := 0',
                                       nav3r_minus_x=dict(primary=nm['primary']), x_minus_mtu3d=dict(primary=zero),
                                       construction_verified=res['nav_construction_check'][arm]['equal_to_mtu3d_by_construction'])
    table = {}
    for lab, key in PRIMARIES:
        c = res['comparisons'].get(key)
        if c is None: continue
        p = c['nav3r_minus_x']['primary']; q = c['x_minus_mtu3d']['primary']
        table[lab] = dict(key=key, n=p['n'], nav3r_minus_x_pp=round(100 * p['difference'], 2), ci95_pp=[round(100 * x, 2) for x in p['ci95']], signflip_p=p['signflip_p'],
                          x_minus_mtu3d_pp=round(100 * q['difference'], 2), x_minus_mtu3d_ci95_pp=[round(100 * x, 2) for x in q['ci95']], x_minus_mtu3d_p=q['signflip_p'])
    adj = holm({lab: t['signflip_p'] for lab, t in table.items()}) if len(table) == len(PRIMARIES) else {}
    for lab, t in table.items():
        t['holm_p'] = adj.get(lab); t['holm_significant_positive'] = (adj.get(lab) is not None and adj[lab] < 0.05 and t['nav3r_minus_x_pp'] > 0)
        t['ci_includes_0'] = t['ci95_pp'][0] <= 0 <= t['ci95_pp'][1]
    res['primary_table'] = table; res['holm'] = dict(family=[lab for lab, _ in PRIMARIES], complete=bool(adj), alpha=0.05)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(dict(self_test=st['passed'], primary=table), indent=1))


if __name__ == '__main__':
    main()
