"""EXT360 helpers for the actual-cluster replay / scoring copies (2026-10-11, bare_understanding_actual_clusters_ext360_20261011_r1;
prereg und_ext_prereg_20261011/PREREG_UND_FIXEDSTATE_EXT360_ZH.md s.4).

* use_route(name): redirects the pinned read-out common module bare_redo_und_readout_20261007_r1/und_readout_common_v1_1
  (imported read-only, NOT modified) to one route package + selection file.  Only U.ROUTE and U.load_selection are replaced;
  the replacement checks the selection file sha256 against the route package config pin (and, for the EXT360 package,
  against its build/selection_manifest.json).  route_index / resolve_run / slot_decisions / commit_inflow are the
  original functions (label / GT dirs from each run's newest validated completion file).
      ext360    -> bare_und_route_ext360_20261011_r1, selection360.json, runs/*_chunk*      (production)
      smoke_old -> bare_und_route_ext360_20261011_r1, selection_smoke_old.json, smoke_runs/* (engineering smoke, 4 OLD ids)
      orig180   -> bare_redo_und_route_20261007_r1, selection180.json, runs/*_chunk*        (read-only validation)
* build_panel(idx): ALL label-slot states of every complete episode (the original 1010-state panel rule), with the fields of
  bare_understanding_iou_e1p1_20261009_r1/prepare_panel.py, taken from the route itself (label v3 rows, GT v2 index + clouds,
  same-state pair rows) instead of R4 / R5 rows.
* head_natives / natives_equal: the deployed native candidate arrays (replay reads them from the inflow file) must equal the
  capture worker's head cache of the same decision (an independently written file, sha-pinned in the pair row).
* merge_replay / validate_replay: merge of per-shard replay outputs + the internal consistency checks that replace the
  cross-checks against the old (180-episode) sidecar: M0 map sha / step / count at every replayed decision, episode
  markers clean, same-input instrumented == reference proposer (asserted in the replay itself, re-checked here), natives ==
  head cache, point_selected <=> winner and decision >= 4, cluster files sha-checked.
Writes only into paths given by the caller (inside this package)."""
import glob
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent
PUB = H.parent
READOUT = PUB / 'bare_redo_und_readout_20261007_r1'
NEW_ROUTE = PUB / 'bare_und_route_ext360_20261011_r1'
OLD_ROUTE = PUB / 'bare_redo_und_route_20261007_r1'
ROUTES = {
    'ext360': dict(route=NEW_ROUTE, selection='selection360.json', runs='runs/*_chunk*', manifest=True),
    'smoke_old': dict(route=NEW_ROUTE, selection='selection_smoke_old.json', runs='smoke_runs/*', manifest=True),
    'orig180': dict(route=OLD_ROUTE, selection='selection180.json', runs='runs/*_chunk*', manifest=False),
}
N_SCENES = 36
NATIVE_KEYS = (('native_query_locs_mtu3d', 'query_locs_mtu3d', np.float32), ('native_real_obj_mask', 'real_obj_mask', bool),
               ('native_ground_logits', 'baseline_ground_logits', np.float32), ('native_decision_logits', 'baseline_decision_logits', np.float32))

sys.dont_write_bytecode = True
if str(READOUT) not in sys.path:
    sys.path.insert(0, str(READOUT))
import und_readout_common_v1_1 as U  # noqa: E402  (read-only import of the pinned read-out code)

ACTIVE = {}


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def rows(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def use_route(name):
    spec = ROUTES[name]; route = spec['route']; f = route / spec['selection']
    got = sha(f)
    pin = json.loads((route / 'package_config.json').read_text())['code_sha256'].get(spec['selection'])
    if name != 'smoke_old':
        assert pin == got, (name, 'selection file != route package config pin', pin, got)
    elif pin is not None:  # smoke selection is pinned only while the smoke configs are active
        assert pin == got, (name, 'selection file != route package config pin', pin, got)
    if spec['manifest']:
        man = json.loads((route / 'build/selection_manifest.json').read_text())
        assert man['files'][spec['selection']]['sha256'] == got, (name, 'selection file != build/selection_manifest.json')

    def load_selection(route=route):
        assert Path(route) == spec['route'], ('load_selection called for another route', route)
        assert sha(f) == got, 'selection file changed'
        sel = json.loads(f.read_text())
        return {e['identity_sha256']: e for e in sel['episodes']}, sel

    U.ROUTE = route; U.load_selection = load_selection
    U._V1.ROUTE = route; U._V1.load_selection = load_selection
    info = dict(name=name, route=str(route), selection=str(f), selection_sha256=got, selection_config_pin=pin, runs=str(route / spec['runs']))
    ACTIVE.clear(); ACTIVE.update(info)
    return info


def route_index(name, run_dirs=None):
    info = use_route(name)
    sel, payload = U.load_selection()
    dirs = sorted(glob.glob(info['runs'])) if run_dirs is None else sorted(str(d) for d in run_dirs)
    return info, sel, payload, U.route_index(dirs, sel)


def build_panel(idx):
    """every label-slot state of every complete episode; fields = prepare_panel.py (iou_e1p1)."""
    panel = []
    for ident in sorted(idx):
        e = idx[ident]; rec = e['record']
        assert e['gt'] is not None and e['label_complete'] and e['gt_complete'], (ident[:12], 'labels / GT clouds incomplete')
        for dec in U.slot_decisions(e):  # label v3 rows, cross-checked against the GT v2 index
            w = [x for x in e['gt']['written'] if int(x['decision_index']) == dec]
            assert len(w) == 1, (ident[:12], dec, 'GT state missing')
            gp = Path(e['gt_dir']) / f'{ident}_{dec:04d}.npz'
            digest = sha(gp)
            assert digest == w[0]['sha256'], (ident[:12], dec, 'GT cloud changed after export')
            with np.load(gp) as g:
                assert int(g['decision_index']) == dec and int(g['step']) == int(rec['decision_trace'][dec]['step']), (ident[:12], dec)
                targets = sorted(int(x) for x in g['targets'])
                seen = sorted(set(int(x) for x in np.unique(g['instance'])))
                step = int(g['step'])
            lab = e['labels'][dec]; lh = e['pairs'][dec]['long_history']
            assert int(lab['decision_index']) == dec and lab['identity'] == ident
            panel.append(dict(identity=ident, decision=dec, scene=e['scene'], category=e['category'], subset=e['subset'], stage=lh['stage'],
                              gt_path=str(gp), gt_sha256=digest, step=step, target_ids=targets, seen_ids=seen,
                              visible_target_ids=sorted(set(targets) & set(seen)), source_observed_target=bool(lab['observed_target']),
                              source_completion=e['completion']))
    keys = [(p['identity'], p['decision']) for p in panel]
    assert len(set(keys)) == len(keys)
    return panel


def head_natives(pair, dec):
    p = Path(pair['cache_path'])
    assert sha(p) == pair['cache_sha256'], ('head cache changed after capture', str(p))
    with np.load(p) as z:
        assert int(z['decision_index']) == int(dec) == int(pair['decision_index']), (str(p), dec)
        return {k: np.array(z[k]) for _, k, _ in NATIVE_KEYS}


def natives_equal(r, hc):
    for rk, hk, dt in NATIVE_KEYS:
        a = np.asarray(r[rk], dt); b = np.asarray(hc[hk]).astype(dt, copy=False)
        if a.shape != b.shape or not np.array_equal(a, b):
            return False
    return True


def merge_replay(base, nshards):
    """concatenate per-shard replay outputs (shardKK/{deployment.jsonl, rows_shardKK.jsonl}) into base/merged/."""
    base = Path(base); out = base / 'merged'; out.mkdir()
    dep, rr, keys, idents, files = [], [], set(), set(), {}
    for k in range(nshards):
        d = base / f'shard{k:02d}'
        fd, fr = d / 'deployment.jsonl', d / f'rows_shard{k:02d}.jsonl'
        files[str(fd)] = sha(fd); files[str(fr)] = sha(fr)
        for r in rows(fd):
            kk = (r['identity'], r['decision'])
            assert kk not in keys, ('duplicate deployment row across shards', kk)
            keys.add(kk); dep.append(r)
        for r in rows(fr):
            if r.get('kind') == 'episode':
                assert r['identity'] not in idents, ('episode replayed in two shards', r['identity'][:12])
                idents.add(r['identity'])
            rr.append(r)
    (out / 'deployment.jsonl').write_text(''.join(json.dumps(r, allow_nan=False) + '\n' for r in dep))
    (out / 'rows.jsonl').write_text(''.join(json.dumps(r, allow_nan=False) + '\n' for r in rr))
    m = dict(shards=nshards, deployment_rows=len(dep), episode_markers=len(idents), source_files=files,
             deployment_sha256=sha(out / 'deployment.jsonl'), rows_sha256=sha(out / 'rows.jsonl'))
    (out / 'merge.json').write_text(json.dumps(m, indent=1))
    return m


def validate_replay(merged, panel, ids, route_name):
    """internal consistency of one (merged) replay; replaces the old-sidecar cross-checks (no old sidecar exists for new ids)."""
    merged = Path(merged); ids = set(ids)
    rr = rows(merged / 'rows.jsonl')
    ee = [r for r in rr if r.get('kind') == 'episode']
    assert len(ee) == len(ids) and {e['identity'] for e in ee} == ids, ('episode markers', len(ee), len(ids))
    att = {}
    for e in ee:
        assert e['m0_ok'] and not e['error'] and not e['invalid'] and not e['gt_problems'] and not e['highres_mismatch'], (e['identity'][:12], e.get('error'), e.get('gt_problems'))
        att[e['identity']] = e['attempt']
    m0 = set()
    for r in rr:
        if r.get('kind') in ('decision', 'slot') and r.get('inflow') and att.get(r['identity']) == r['attempt']:
            assert r.get('m0_sha_ok') is True and r.get('m0_step_ok') is True and r.get('m0_count_ok') is True, ('M0 sha/step/count', r['identity'][:12], r['decision'])
            m0.add((r['identity'], r['decision']))
    info, sel, payload, idx = route_index(route_name)
    side = rows(merged / 'deployment.jsonl'); by = {(r['identity'], r['decision']): r for r in side}
    assert len(by) == len(side)
    for k, r in by.items():
        assert k[0] in ids
        assert r['same_input_equal'] is True, k
        assert r['point_selected'] == (r['winner'] is not None and int(r['decision']) >= 4), k
        hc = head_natives(idx[k[0]]['pairs'][k[1]]['pair'], k[1])
        assert natives_equal(r, hc), ('deployed native arrays != head cache', k)
        assert k in m0, ('deployment row at a decision without an M0-checked inflow', k)
    states = [p for p in panel if p['identity'] in ids]
    no_row = sel_n = 0
    for p in states:
        k = (p['identity'], p['decision'])
        if k not in by:
            no_row += 1  # deployed P1 never ran here (no point cache / adopted policy not encoded) -> point arm = baseline
            continue
        r = by[k]
        if r['point_selected']:
            cp = Path(r['cluster_path'])
            assert cp.exists() and sha(cp) == r['cluster_sha256'], ('cluster file', k)
            with np.load(cp) as z:
                assert len(z['selected_world']) == int(r['n_selected']) == int(r['winner']['n']), ('cluster size', k)
            sel_n += 1
    return dict(passed=True, route=info, episodes=len(ee), states=len(states), decisions=len(side), m0_checked_decisions=len(m0),
                same_input_exact=True, native_equals_head_cache=True, panel_states_without_deployment_row=no_row, point_selected_states=sel_n,
                rolled_back_merges=int(sum(e['rolled_back_merges'] for e in ee)), policy_dependent=int(sum(len(e['policy_dependent']) for e in ee)))
