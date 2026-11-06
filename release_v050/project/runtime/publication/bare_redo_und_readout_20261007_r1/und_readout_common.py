"""build-readout (redo 2026-10-07; reports/redo_20261007/recipes/recipe_und.md R4-R6, PLAN_REDO_ZH.md s.4): shared code of
the understanding read-out stages R4 (proposal replay), R5 (aligned read-out) and R6 (statistics).

* components.json: ONE file names every trained component (identity head + theta_D, S1 backbone / pointsem head, verifier,
  Platt, theta_q, adopted memory policy) and every code file the read-out executes, each as {"path", "sha256"}; every pin
  is re-hashed at load time (a "<FILL" placeholder or a drifted file is a hard error).  status "FINAL" = endpoint run;
  status "OLD_PLACEHOLDER_CODE_TEST_ONLY" = the currently deployed (pre-redo) components, used ONLY to test code paths.
* MapState: VERBATIM copy of bare_memhorizon_20261001_r1/mh_replay_v3.py MapState (sha 7897f510..., all 6 kinds of the
  12-policy grid lru / nearest / hybrid / twotier / protect / range), so whatever policy the M5 reselection adopts can be
  replayed.  It is driven by commit_inflow() with STRICT step checks and NO rollback heuristic:
    - the route inflow (bare_redo_und_route_20261007_r1, U-TX) holds COMMITTED merges only; the deployed worker restores
      cumulative.step on a rollback (mtu3d_objectnav_worker.py l.5467), so every committed merge must carry
      recorded step == replay step and every decision map_step == replay step.  p1v2_common.MapState.merge_recorded /
      sync_decision (bare_redo_p1_20261007_r1) would "explain" a step one below the replay step as a rollback and undo a
      merge - correct for the OLD inflow recorder (rolled-back merges inside the inflow), but on committed-only inflow it can
      only fire on corrupted data and would then mask the error.  It is therefore NOT used here (explicitly disabled).
    - rolled-back merges (inflowtx sidecar) are skipped for the reference policy M0 (exact: the deployed map is M0).  For any
      other policy the deployed rejection is the same when that policy's PTv3 package is bit-identical to M0's at the
      rollback point (the preflight that raises reads the package + pose); then the merge is skipped as well.  If the
      packages differ the outcome is policy-dependent -> the policy is marked invalid for the rest of the episode
      (technical exclusion, counted; p1v2_common raises in this case).  Residual assumption (UNVERIFIED, edge only): a
      rejection that depended on the PTv3 max_points of the policy (cap + coarse_cap) rather than on the package.
* route index (complete records, same-state pairs, und_audit rows, label v3 rows, GT v2 index), purity rules, sha helpers.
No file outside the output directories given on the command line is ever written.
"""
import glob
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parent
R = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime')
ROUTE = R / 'publication/bare_redo_und_route_20261007_r1'
GOAL_CATS = ['bed', 'chair', 'plant', 'sofa', 'toilet', 'tv_monitor']
COMPONENTS_SCHEMA = 'nav3r-und-readout-components/v1'
STATUS_FINAL = 'FINAL'
STATUS_OLD = 'OLD_PLACEHOLDER_CODE_TEST_ONLY'
GT_NN_RADIUS_M = 0.10        # v1 / mh_replay_v3 / p1v2 rule: nearest GT point within 0.10 m, else unmatched (-1)
MIN_SUPPORT = 50             # label v3 / v2 MIN_SUPPORT
FORBIDDEN_GPUS = {'4', '6', '7'}

VOXEL = 0.03; OFF = 1 << 20


# --------------------------------------------------------------------------------------------------------------------
# hashing / pinned imports
# --------------------------------------------------------------------------------------------------------------------
def sha256_file(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def sha256_arrays(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str(a.dtype).encode()); h.update(json.dumps(list(a.shape)).encode()); h.update(a.tobytes())
    return h.hexdigest()


def load_pinned_module(name, path, sha):
    """import a module by explicit path after a sha256 check; registered under `name` (clash with another file = error)."""
    path = Path(path)
    got = sha256_file(path)
    if got != sha:
        raise RuntimeError(f'pinned module drifted: {path} {got} != {sha}')
    mod = sys.modules.get(name)
    if mod is not None:
        if Path(getattr(mod, '__file__', '')).resolve() != path.resolve():
            raise RuntimeError(f'module name clash for {name}: {getattr(mod, "__file__", None)} vs {path}')
        return mod
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def check_gpu_env():
    v = os.environ.get('CUDA_VISIBLE_DEVICES')
    if v is None:
        raise RuntimeError('set CUDA_VISIBLE_DEVICES explicitly (GPU 5 for this package; never 4/6/7)')
    if any(x.strip() in FORBIDDEN_GPUS for x in v.split(',') if x.strip()):
        raise RuntimeError(f'CUDA_VISIBLE_DEVICES={v}: GPUs 4/6/7 are reserved for habitat jobs')
    return v


# --------------------------------------------------------------------------------------------------------------------
# components.json
# --------------------------------------------------------------------------------------------------------------------
def _pins(node, prefix=''):
    """yield (dotted key, dict) for every {"path", "sha256"} leaf."""
    if isinstance(node, dict):
        if 'path' in node and 'sha256' in node and len(set(node) - {'path', 'sha256', 'note'}) == 0:
            yield prefix, node
            return
        for k, v in node.items():
            yield from _pins(v, f'{prefix}.{k}' if prefix else k)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _pins(v, f'{prefix}[{i}]')


def _placeholders(node, prefix=''):
    if isinstance(node, str):
        if '<FILL' in node:
            yield prefix
    elif isinstance(node, dict):
        for k, v in node.items():
            yield from _placeholders(v, f'{prefix}.{k}' if prefix else k)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _placeholders(v, f'{prefix}[{i}]')


def load_components(path, allowed_status=(STATUS_FINAL, STATUS_OLD)):
    path = Path(path)
    c = json.loads(path.read_text(encoding='utf-8'))
    if c.get('schema') != COMPONENTS_SCHEMA:
        raise RuntimeError(f'components schema {c.get("schema")} != {COMPONENTS_SCHEMA}')
    if c.get('status') not in allowed_status:
        raise RuntimeError(f'components status {c.get("status")} not in {allowed_status}')
    ph = list(_placeholders(c))
    if ph:
        raise RuntimeError(f'components file still has placeholders: {ph}')
    checked = {}
    for key, pin in _pins(c):
        got = sha256_file(pin['path'])
        if got != pin['sha256']:
            raise RuntimeError(f'component {key} drifted: {pin["path"]} {got} != {pin["sha256"]}')
        checked[key] = got
    # internal consistency
    h = c['identity_head']; p1 = c['p1']; mem = c['memory']
    assert h['inputs'] == 'qfeat+logit', 'the read-out supports the deployed qfeat+logit head family only (slim cache has no local memory)'
    assert h['query_feature_precision'] == 'fp16_roundtrip', 'F4 rule: query features .half().float() before the head'
    assert isinstance(h['theta_D'], (int, float)) and isinstance(p1['theta_q'], (int, float))
    cal = json.loads(Path(p1['calibration_json']['path']).read_text())['mtu3d_platt']
    assert float(cal['a']) == float(p1['platt']['a']) and float(cal['b']) == float(p1['platt']['b']), ('platt a/b differ from calibration_json', cal, p1['platt'])
    assert mem['reference']['name'] == 'M0' and mem['reference'] == dict(name='M0', kind='lru', cap=131072), mem['reference']
    assert mem['adopted']['kind'] in ('lru', 'nearest', 'hybrid', 'twotier', 'protect', 'range'), mem['adopted']
    c['_path'] = str(path); c['_sha256'] = sha256_file(path); c['_checked_pins'] = checked
    return c


def policy_spec(c, which):
    s = dict(c['memory'][which]); s.pop('note', None)
    return s


def prep_max_points(spec):
    """mh_policy_patch: PTv3 max_points = total policy capacity (cap + coarse tier)."""
    return int(spec['cap']) + int(spec.get('coarse_cap', 0))


# --------------------------------------------------------------------------------------------------------------------
# MapState: VERBATIM mh_replay_v3.MapState (bare_memhorizon_20261001_r1/mh_replay_v3.py, sha 7897f510...).  Do not edit;
# tests/test_cpu_v1.py checks the source text of every method against the original and replays the smoke inflow with both.
# --------------------------------------------------------------------------------------------------------------------
def vkeys(points, voxel):
    g = np.floor(np.asarray(points, np.float32) / np.float32(voxel)).astype(np.int64) + OFF
    return (g[:, 0] << 42) | (g[:, 1] << 21) | g[:, 2]


class MapState:
    def __init__(self, spec):
        self.spec = spec; self.kind = spec['kind']; self.cap = int(spec['cap'])
        self.points = np.empty((0, 3), np.float32); self.colors = np.empty((0, 3), np.uint8); self.conf = np.empty((0,), np.float32)
        self.obs = np.empty((0,), np.float32); self.last = np.empty((0,), np.int64); self.step = 0
        self.protected = {}  # M5: voxel key -> step of last confirmation
        self.coarse = dict(points=np.empty((0, 3), np.float32), colors=np.empty((0, 3), np.uint8), conf=np.empty((0,), np.float32), obs=np.empty((0,), np.float32), last=np.empty((0,), np.int64))
        self.merge_seconds = 0.0; self.n_merges = 0

    def age(self, last=None):
        last = self.last if last is None else last
        return (self.step - 1 - last).clip(min=0).astype(np.float32) if len(last) else np.empty((0,), np.float32)

    def sha(self):
        h = hashlib.sha256()
        for a, dt in ((self.points, np.float32), (self.colors, np.uint8), (self.conf, np.float32), (self.obs, np.float32), (self.last, np.int64)):
            h.update(np.ascontiguousarray(a, dtype=dt).tobytes())
        return h.hexdigest()

    def merge(self, points, colors, conf, pose):
        t0 = time.perf_counter()
        if self.kind == 'range' and len(points):
            m = np.linalg.norm(points - pose[:3, 3], axis=1) <= self.spec['r_int']; points, colors, conf = points[m], colors[m], conf[m]
        n_new = len(points)
        all_points = np.concatenate((self.points, points), axis=0); all_colors = np.concatenate((self.colors, colors), axis=0); all_conf = np.concatenate((self.conf, conf), axis=0)
        all_count = np.concatenate((self.obs, np.ones(n_new, np.float32)), axis=0); all_last = np.concatenate((self.last, np.full(n_new, self.step, np.int64)), axis=0)
        if not len(all_points):
            self.step += 1; self.merge_seconds += time.perf_counter() - t0; self.n_merges += 1; return
        keys = vkeys(all_points, VOXEL)
        ukeys, inverse = np.unique(keys, return_inverse=True); inverse = inverse.reshape(-1)
        obs_sum = np.zeros(len(ukeys), np.float32); last_obs = np.full(len(ukeys), -1, np.int64)
        np.add.at(obs_sum, inverse, all_count); np.maximum.at(last_obs, inverse, all_last)
        qorder = np.argsort(-all_conf, kind='stable'); _, first = np.unique(inverse[qorder], return_index=True)
        selected = qorder[first]; sv = inverse[selected]
        if len(selected) > self.cap:
            c = all_conf[selected]; last = last_obs[sv]
            if self.kind in ('lru', 'range', 'twotier'):
                order = np.lexsort((-c, -last))
            elif self.kind == 'nearest':
                p = all_points[selected].astype(np.float64); d = np.hypot(p[:, 0] - float(pose[0, 3]), p[:, 2] - float(pose[2, 3]))
                order = np.lexsort((-c, -last, d))
            elif self.kind == 'hybrid':
                p = all_points[selected].astype(np.float64); d = np.hypot(p[:, 0] - float(pose[0, 3]), p[:, 2] - float(pose[2, 3]))
                order = np.lexsort((-c, (self.step - last) + self.spec['kappa'] * d))
            elif self.kind == 'protect':
                prot = np.isin(ukeys[sv], np.fromiter(self.protected.keys(), np.int64, len(self.protected))) if self.protected else np.zeros(len(sv), bool)
                order = np.lexsort((-c, -last, ~prot))
            else:
                raise ValueError(self.kind)
            keep = order[:self.cap]
            if self.kind == 'twotier':
                ev = order[self.cap:]; es = selected[ev]
                self._coarse_merge(all_points[es], all_colors[es], all_conf[es], obs_sum[sv[ev]], last_obs[sv[ev]])
            selected = selected[keep]; sv = sv[keep]
        o = np.argsort(ukeys[sv], kind='stable'); selected = selected[o]; sv = sv[o]
        self.points = all_points[selected]; self.colors = all_colors[selected]; self.conf = all_conf[selected]; self.obs = obs_sum[sv]; self.last = last_obs[sv]
        self.step += 1; self.merge_seconds += time.perf_counter() - t0; self.n_merges += 1

    def _coarse_merge(self, pts, cols, conf, obs, last):
        cs = self.coarse; cv = self.spec['coarse_voxel']
        ap = np.concatenate((cs['points'], pts)); ac = np.concatenate((cs['colors'], cols)); af = np.concatenate((cs['conf'], conf)); ao = np.concatenate((cs['obs'], obs)); al = np.concatenate((cs['last'], last))
        if not len(ap):
            return
        uk, inv = np.unique(vkeys(ap, cv), return_inverse=True); inv = inv.reshape(-1)
        osum = np.zeros(len(uk), np.float32); lmax = np.full(len(uk), -1, np.int64); np.add.at(osum, inv, ao); np.maximum.at(lmax, inv, al)
        q = np.argsort(-af, kind='stable'); _, first = np.unique(inv[q], return_index=True); sel = q[first]; sv = inv[sel]
        if len(sel) > self.spec['coarse_cap']:
            k = np.lexsort((-af[sel], -lmax[sv]))[:self.spec['coarse_cap']]; sel = sel[k]; sv = sv[k]
        o = np.argsort(uk[sv], kind='stable'); sel = sel[o]; sv = sv[o]
        self.coarse = dict(points=ap[sel], colors=ac[sel], conf=af[sel], obs=osum[sv], last=lmax[sv])

    def package(self):
        pts, cols, conf, obs, age = self.points, self.colors, self.conf, self.obs, self.age()
        n_coarse = 0
        if self.kind == 'twotier' and len(self.coarse['points']):
            fine_c = np.unique(vkeys(self.points, self.spec['coarse_voxel'])) if len(self.points) else np.empty(0, np.int64)
            m = ~np.isin(vkeys(self.coarse['points'], self.spec['coarse_voxel']), fine_c); n_coarse = int(m.sum())
            pts = np.concatenate((pts, self.coarse['points'][m])); cols = np.concatenate((cols, self.coarse['colors'][m])); conf = np.concatenate((conf, self.coarse['conf'][m]))
            obs = np.concatenate((obs, self.coarse['obs'][m])); age = np.concatenate((age, self.age(self.coarse['last'][m])))
        return dict(point_cloud_world=pts, point_colors_uint8=cols, point_confidence=conf, point_observation_count=obs, point_age=age), n_coarse

    def update_protection(self, map_idx, prob):
        """M5: after a decision, protect map voxels whose re-encoded p_goal > tau_keep, release re-encoded ones with p < 0.5."""
        valid = map_idx < len(self.points)
        k = vkeys(self.points[map_idx[valid]], VOXEL); p = prob[valid]
        for key in k[p > self.spec['tau_keep']].tolist():
            self.protected[key] = self.step
        for key in k[p < 0.5].tolist():
            self.protected.pop(key, None)
        if len(self.protected) > self.spec['budget']:
            for key, _ in sorted(self.protected.items(), key=lambda t: t[1])[:len(self.protected) - self.spec['budget']]:
                del self.protected[key]


MAPSTATE_VERBATIM_METHODS = ('__init__', 'age', 'sha', 'merge', '_coarse_merge', 'package', 'update_protection')


def package_sha(pkg):
    return sha256_arrays(*(pkg[k] for k in ('point_cloud_world', 'point_colors_uint8', 'point_confidence', 'point_observation_count', 'point_age')))


# --------------------------------------------------------------------------------------------------------------------
# strict committed-inflow replay (no rollback heuristic; explicit rolled-back-merge handling for non-reference policies)
# --------------------------------------------------------------------------------------------------------------------
class ReplayError(RuntimeError):
    pass


def check_tx(z, t):
    """= und_support.check_tx_against_inflow on loaded arrays (route package U-TX sidecar)."""
    n = int(len(z['update_steps']))
    if int(t['committed_update_count']) != n:
        raise ReplayError(f'tx committed {int(t["committed_update_count"])} != inflow merges {n}')
    starts, ends, rolled = t['tx_buf_start'], t['tx_buf_end'], t['tx_rolled_back']
    if int(np.sum(ends - starts)) != n:
        raise ReplayError('tx ranges do not cover the committed merges')
    if np.any((ends - starts)[rolled]):
        raise ReplayError('rolled-back transaction with a committed merge')
    if not (int(t['tx_n_dropped'].sum()) == len(t['rb_steps']) == int(len(t['rb_counts']))):
        raise ReplayError('tx dropped counts inconsistent')
    if int(t['rb_counts'].sum()) != len(t['rb_points']):
        raise ReplayError('tx rolled-back points inconsistent')
    # rolled-back merges, keyed by the number of committed merges of THIS file applied before them
    rb_at = {}
    for j, ti in enumerate(t['rb_tx_index'].tolist()):
        pos = int(t['tx_buf_start'][ti])
        if int(t['rb_steps'][j]) != int(t['tx_step_before'][ti]):
            raise ReplayError('rolled-back merge step != its transaction step')
        rb_at.setdefault(pos, []).append(j)
    return rb_at


def commit_inflow(states, ref_name, z, t, invalid):
    """apply the committed merges of one inflow file to every MapState (strict), handle rolled-back merges, then check the
    recorded decision map step / sha / count against the REFERENCE (deployed = M0) state.
    states: name -> MapState (all policies advance their step identically); invalid: name -> reason (mutated).
    Returns dict(ref_sha_ok, ref_step_ok, ref_count_ok, rolled_back_merges, policy_dependent=[names])."""
    rb_at = check_tx(z, t)
    steps = z['update_steps']; counts = z['update_counts']; poses = z['update_poses']
    pts_all, cols_all, conf_all = z['points'], z['colors'], z['confidence']
    off = np.concatenate([[0], np.cumsum(counts)])
    if int(off[-1]) != len(pts_all):
        raise ReplayError('inflow update_counts do not cover the points')
    ref = states[ref_name]
    out = dict(rolled_back_merges=0, policy_dependent=[])

    def rollback_point(pos):
        for j in rb_at.get(pos, []):
            out['rolled_back_merges'] += 1
            ref_pkg = None
            for name, st in states.items():
                if name == ref_name or name in invalid:
                    continue  # reference: the deployed map never kept it -> skip (exact)
                # the deployed preflight that rejected the update reads the policy's PACKAGE (incl. an M4 coarse tier),
                # so "same rejection" is guaranteed only for a bit-identical package at the same step
                ref_pkg = ref_pkg or package_sha(ref.package()[0])
                if st.step != ref.step or package_sha(st.package()[0]) != ref_pkg:
                    invalid[name] = f'policy_dependent_rollback(step {int(t["rb_steps"][j])})'
                    out['policy_dependent'].append(name)
                # identical package -> identical deployed rejection -> skip as well

    for u in range(len(steps)):
        rollback_point(u)
        sl = slice(int(off[u]), int(off[u + 1]))
        for name, st in states.items():
            if name in invalid:
                continue
            if int(steps[u]) != st.step:
                raise ReplayError(f'{name}: inflow step {int(steps[u])} != replay step {st.step} (committed-only inflow must be gap-free)')
            st.merge(pts_all[sl], cols_all[sl], conf_all[sl], poses[u])
    rollback_point(len(steps))
    out['ref_step_ok'] = int(z['map_step']) == ref.step
    out['ref_count_ok'] = int(z['map_count']) == len(ref.points)
    out['ref_sha_ok'] = bool(out['ref_step_ok'] and str(z['map_sha256']) == ref.sha())
    for name, st in states.items():
        if name not in invalid and st.step != ref.step:
            raise ReplayError(f'{name} step {st.step} != reference step {ref.step}')
    return out


# --------------------------------------------------------------------------------------------------------------------
# route index (formal: <route>/runs/*_chunk*; tests: a smoke run dir)
# --------------------------------------------------------------------------------------------------------------------
def jsonl(p):
    p = Path(p)
    if not p.exists():
        return []
    return [json.loads(l) for l in p.open(encoding='utf-8') if l.endswith('\n') and l.strip()]


def load_selection(route=ROUTE):
    sel = json.loads((Path(route) / 'selection180.json').read_text())
    cfg = json.loads((Path(route) / 'package_config.json').read_text())
    assert sha256_file(Path(route) / 'selection180.json') == cfg['code_sha256']['selection180.json']
    return {e['identity_sha256']: e for e in sel['episodes']}, sel


def resolve_subdir(d, explicit, pattern, marker):
    """GT / label directory of a run: explicit name, else the single sub-directory matching `pattern` that holds `marker`
    (the GT exporter is versioned - gt_clouds_v2 / gt_clouds_v2_1 / ... - so its name and sha are never hard-coded)."""
    if explicit:
        return d / explicit
    cands = sorted(p for p in d.glob(pattern) if p.is_dir() and (p / marker).exists())
    if len(cands) > 1:
        raise RuntimeError(f'{d}: several {pattern} directories {[c.name for c in cands]} - pass the one to use explicitly')
    return cands[0] if cands else None


def route_index(run_dirs, selection, gt_subdir=None, label_subdir=None):
    """identity -> dict(run_dir, record, pairs{dec: row}, audit{dec: row}, labels{dec: label}, gt{...}, subset, scene, category).
    gt_subdir / label_subdir: directory names inside each run dir (default: auto-detect gt_clouds* with index.jsonl and
    semantic_evaluation* with evaluation_complete.json; ambiguity is an error).
    Only identities of the selection with a COMPLETE record; two complete records of one identity = hard error.
    Label / GT data are taken from the run dir holding the complete record (the scheduler re-queues only missing
    episodes, so a failed shard leaves no complete record)."""
    idx = {}
    for d in sorted(Path(x) for x in run_dirs):
        recs = {}
        for f in sorted((d / 'rollout').glob('records_*.jsonl')):
            for x in jsonl(f):
                if x.get('status') == 'complete' and x['identity_sha256'] in selection:
                    if x['identity_sha256'] in recs or x['identity_sha256'] in idx:
                        raise RuntimeError(f'two complete records for {x["identity_sha256"][:12]} ({d})')
                    recs[x['identity_sha256']] = x
        if not recs:
            continue
        pairs = {}
        for row in jsonl(d / 'rollout/paired_evaluation.jsonl'):
            k = (row['pair']['episode_identity_sha256'], int(row['pair']['decision_index']))
            if k[0] in recs:
                if k in pairs:
                    raise RuntimeError(f'duplicate same-state row {k[0][:12]}:{k[1]} in {d}')
                pairs[k] = row
        aud = {}
        for row in jsonl(d / 'und_audit.jsonl'):
            k = (row['identity_sha256'], int(row['decision_index']))
            if k[0] in recs:
                if k in aud:
                    raise RuntimeError(f'duplicate und_audit row {k[0][:12]}:{k[1]} in {d}')
                aud[k] = row
        lab_dir = resolve_subdir(d, label_subdir, 'semantic_evaluation*', 'evaluation_complete.json')
        lab_done = json.loads((lab_dir / 'evaluation_complete.json').read_text()) if lab_dir is not None and (lab_dir / 'evaluation_complete.json').exists() else None
        labels = {}
        if lab_done is not None:
            if lab_done.get('source_rows_sha256') != sha256_file(d / 'rollout/paired_evaluation.jsonl'):
                raise RuntimeError(f'label v3 snapshot does not match the paired rows of {d}')
            for name in lab_done['results']:
                lab = json.loads((lab_dir / name).read_text())
                labels[(lab['identity'], int(lab['decision_index']))] = lab
        gt_dir = resolve_subdir(d, gt_subdir, 'gt_clouds*', 'index.jsonl')
        gt_index = {g['identity']: g for g in jsonl(gt_dir / 'index.jsonl')} if gt_dir is not None else {}
        gt_done = json.loads((gt_dir / 'done.json').read_text()) if gt_dir is not None and (gt_dir / 'done.json').exists() else None
        for ident, rec in recs.items():
            n = int(rec['decision_count'])
            e = dict(run_dir=str(d), record=rec, subset=selection[ident]['subset'], scene=selection[ident]['scene_id'],
                     category=selection[ident]['object_category'],
                     pairs={k[1]: v for k, v in pairs.items() if k[0] == ident},
                     audit={k[1]: v for k, v in aud.items() if k[0] == ident},
                     labels={k[1]: v for k, v in labels.items() if k[0] == ident},
                     label_complete=lab_done is not None and lab_done.get('status') == 'complete_snapshot',
                     gt=gt_index.get(ident), gt_complete=gt_done is not None, n_decisions=n,
                     gt_dir=None if gt_dir is None else str(gt_dir), gt_exporter_sha256=(gt_done or {}).get('exporter_sha256'),
                     label_dir=None if lab_dir is None else str(lab_dir), labeler_sha256=(lab_done or {}).get('labeler_sha256'))
            idx[ident] = e
    return idx


def slot_decisions(e):
    """slot states = label v3 rows; cross-checked against the GT v2 index (validate_run asserts equality per run)."""
    labs = sorted(e['labels'])
    if e['gt'] is not None:
        gts = sorted(int(w['decision_index']) for w in e['gt']['written'])
        if e['label_complete'] and gts != labs:
            raise RuntimeError(f'{e["record"]["identity_sha256"][:12]}: label slot states {labs} != GT cloud states {gts}')
    return labs


# --------------------------------------------------------------------------------------------------------------------
# purity / correctness rules (candidate side: label v3 positives_by_rule; proposal side: the SAME float expressions as
# label_v3.positives_by_rule applied to the proposal's GT instance histogram, total = all cluster points incl. unmatched)
# --------------------------------------------------------------------------------------------------------------------
def prop_stats(prop, targets):
    gt = prop['gt']; cnt = dict(zip(gt['ids'], gt['counts'])); n = int(prop['n'])
    assert sum(gt['counts']) == n, ('histogram does not cover the cluster', sum(gt['counts']), n)
    single = max([cnt.get(int(t), 0) for t in targets], default=0); anyt = sum(cnt.get(int(t), 0) for t in targets)
    return dict(n=n, single=single, any=anyt, unmatched=int(cnt.get(-1, 0)))


PROPOSAL_RULES = {
    'single_gt_050': lambda s, ms: s['n'] >= ms and s['single'] > s['n'] * 0.5,
    'any_ge_050_nomin': lambda s, ms: s['any'] >= s['n'] * 0.5,           # the OLD proposal rule (purity_target >= 0.5, no support floor)
    'any_ge_060': lambda s, ms: s['n'] >= ms and s['any'] >= s['n'] * 0.6,
}

# name -> (candidate positive set key in label v3 positives_by_rule, proposal rule, observed flag)
READOUT_RULES = {
    'primary_sym_single_gt050': ('single_gt_050', 'single_gt_050', 'observed_target'),
    'sens_old_asym': ('single_gt_050', 'any_ge_050_nomin', 'observed_target'),
    'sens_any_ge060': ('any_ge_060', 'any_ge_060', 'observed_target'),
    'sens_observed_mtu3d_input_only': ('single_gt_050', 'single_gt_050', 'observed_target_mtu3d_input_only'),
}
PRIMARY_RULE = 'primary_sym_single_gt050'


# --------------------------------------------------------------------------------------------------------------------
# R4 rows reader (used by R5 / R6)
# --------------------------------------------------------------------------------------------------------------------
def load_r4(r4_dir):
    """accepted R4 blocks: rows whose attempt id equals the episode marker's attempt (a killed attempt leaves orphan rows)."""
    rows = []
    for f in sorted(Path(r4_dir).glob('rows_shard*.jsonl')):
        rows += jsonl(f)
    eps = {}
    for x in rows:
        if x.get('kind') == 'episode':
            if x['identity'] in eps:
                raise RuntimeError(f'two R4 episode markers for {x["identity"][:12]}')
            eps[x['identity']] = x
    slot = {}; n_orphan = 0
    for x in rows:
        if x.get('kind') != 'slot':
            continue
        ep = eps.get(x['identity'])
        if ep is None or ep['attempt'] != x['attempt']:
            n_orphan += 1; continue
        k = (x['identity'], int(x['decision']), x['policy'])
        if k in slot:
            raise RuntimeError(f'duplicate accepted R4 slot row {k}')
        slot[k] = x
    metas = [json.loads(p.read_text()) for p in sorted(Path(r4_dir).glob('meta_shard*.json'))]
    return eps, slot, n_orphan, metas
