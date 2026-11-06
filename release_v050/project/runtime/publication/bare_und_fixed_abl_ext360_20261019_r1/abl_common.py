"""Shared code of the EXT360 fixed-trajectory understanding ablations (2026-10-19, package bare_und_fixed_abl_ext360_20261019_r1;
prereg und_abl_prereg_20261019/PREREG_UND_ABLATIONS_ZH.md s.2/3/5/7).

Arm semantics are taken from the navigation ablation package bare_paper_ablations_20261012_r2 BY CODE, never re-typed:
  * every executed source is sha256-pinned (PINS) and read-only;
  * nav3r_p1_control / NAV3R_WrongScene are extracted (ast) from the pinned e1p1abl_worker_entry_v1.py patch string and
    exec'd unchanged; the abl_raw CumulativeRawRGBD patches are the pinned entry's own replace_once() strings applied to the
    CumulativeRawRGBD class source extracted from the pinned worker; the M5 helpers (NAV3R_MH, mh_protect_update) are the
    pinned mh_policy_patch.HELPERS text; the coordinate control (apply_pre_ptv3_coordinate_control + helpers) is extracted
    from the pinned worker.  Extracted sources are compiled with `from __future__ import annotations` like the worker.
  * the no-gate proposer is p1_proposals_abl.PointProposer (pinned) with the abl_nogate p1 spec of the nav package config.
Nothing outside this package is ever written."""
import sys as _sys
_sys.dont_write_bytecode = True
import __future__
import ast
import copy
import hashlib
import importlib.util
import json
import sys
import textwrap
import types
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent
PUB = H.parent
NAVABL = PUB / 'bare_paper_ablations_20261012_r2'
WS_BANK = PUB / 'paper_ws_bank_20261012'
CAPTURE = PUB / 'bare_und_route_ext360_20261011_r1'
PUBLISHED = PUB / 'bare_understanding_actual_clusters_ext360_20261011_r1'
READOUT = PUB / 'bare_redo_und_readout_20261007_r1'
RAWFRAMES = PUB / 'bare_und_ext360_rawframes_20261019_r1'
EVERYPKG = PUB / 'bare_und_route_ext360_every_20261019_r1'
CODE = PUB.parent / 'staging/memory_fix_20260921/code'
WORKER = CODE / 'scripts/mtu3d_objectnav_worker.py'
R4 = READOUT / 'r4_proposal_replay_v1_1.py'
INST = PUB / 'bare_understanding_aabb_fix_e1p1_20261009_r1/cluster_diagnosis_r1/replay_clusters.py'
PANEL = PUBLISHED / 'panel.json'
PUBLISHED_SCORES = PUBLISHED / 'scores_actual_r2'

PINS = {
    str(NAVABL / 'e1p1abl_worker_entry_v1.py'): '1d8e9ec145925649b804c550c3a7dd49fe21fcaa6a79e7b7e08ae38b713f6cac',
    str(NAVABL / 'mh_policy_patch.py'): '61a0593dd54d7ad310b6af94f7aed94d61a1b4622e553543155a6c0fadd6a15c',
    str(NAVABL / 'p1_proposals_abl.py'): 'd36c0bec44ca025638148e699d3a7e888b1cc11aaac06bc10cae6937cdbe4a04',
    str(NAVABL / 'p1_proposals.py'): '0a40ed5f75aca6f155eda17b9ef6ab27b42c0dfbcb1d1b5a5524e7242ce5a146',
    str(NAVABL / 'ablation_arms.json'): '78904087c988e17bf956842f08f79c4961e0348f77ad9a60722b122afcc48560',
    str(WORKER): 'a7c52c11921fef7d84c4afdb5c10861447ddf20e324a04456700881372f46a06',
    str(WS_BANK / 'ws_catalog.json'): 'c2eb5af64b0ed0146a05237cca86d8c21437622d2f3c499ecf6f5ec7bfa8d863',
    str(R4): '8b0d41fa23c08bd5719e758a0d495d713c58cc5197e6582c3d089a4586c0fe79',
    str(INST): '3e78c110b2a142bad9dd1d5d201686742b44104cd9a7ab44cfe5c79ccff41a4b',
    str(PANEL): '0a6c05717e52b9f0128eb1d64894e60edb52a2405a6b24283910711b6265963c',
    str(PUBLISHED / 'replay_actual.py'): '22bfb5f8c1cf7a6877dee06c30ecca1584305cdca586879d83f0eaf3e218388f',
    str(PUBLISHED / 'score_actual.py'): 'a789d580b6e1636acadccb35a5872cddacf4eb2d67d69cb242bdd7c5b2a407be',
    str(PUBLISHED / 'ext_common.py'): '28df0f2d0cc695ef018c1ce845381bfa3eed6398d5afce701c7bda843ede1e41',
}
P1_PROPOSALS_SHA = '0a40ed5f75aca6f155eda17b9ef6ab27b42c0dfbcb1d1b5a5524e7242ce5a146'
P1_PROPOSALS_ABL_SHA = PINS[str(NAVABL / 'p1_proposals_abl.py')]
GOAL_CATS = ['bed', 'chair', 'plant', 'sofa', 'toilet', 'tv_monitor']

# readout arm -> navigation ablation arm (bare_paper_ablations_20261012_r2/ablation_arms.json) + expected ablation fields
ARMS = {
    'nav3r_repro': dict(nav_arm=None, kind='deployed'),
    'nogate': dict(nav_arm='abl_nogate', kind='nogate', expect=dict(point_control='none', p1_control='nogate', p1_override={'theta_q': 0.0, 'persist': 1, 'compare_mtu3d': False})),
    'ptv3z': dict(nav_arm='abl_ptv3zero', kind='feature', expect=dict(point_control='none', p1_control='ptv3_zero')),
    'fshuf': dict(nav_arm='abl_fshuf', kind='feature', expect=dict(point_control='none', p1_control='feature_shuffle')),
    'coord': dict(nav_arm='abl_coord', kind='coord', expect=dict(point_control='pre_ptv3_axis_scramble', p1_control='none')),
    'ws1': dict(nav_arm='abl_ws1', kind='ws', rank=1, expect=dict(point_control='none', p1_control='wrong_scene_1')),
    'ws2': dict(nav_arm='abl_ws2', kind='ws', rank=2, expect=dict(point_control='none', p1_control='wrong_scene_2')),
    'ws3': dict(nav_arm='abl_ws3', kind='ws', rank=3, expect=dict(point_control='none', p1_control='wrong_scene_3')),
    'raw': dict(nav_arm='abl_raw', kind='raw', expect=dict(point_control='raw_rgbd_ptv3', p1_control='none')),
    'every': dict(nav_arm='abl_everyobs', kind='every', expect=dict(point_control='none', p1_control='none', update_schedule='every_observation')),
}
PRIMARY_ARMS = ('raw', 'ws', 'coord', 'nogate', 'ptv3z', 'fshuf', 'every')  # Holm family (prereg s.5); 'ws' = mean of ws1..ws3
# nav decision-index rule (MTU3D hm3d-online/data_utils.py decision(): choose_object requires decision_num > min_decision_num,
# min_decision_num = 3 in the deployed worker (mtu3d_objectnav_worker.py l.3965), or an empty frontier list).  A P1 winner is
# inserted as an object candidate with Decision := object, so it becomes the navigation target only from decision 4 on;
# the published read-out uses point_selected = winner is not None and decision >= 4 (replay_actual.py l.42).  Same for every arm,
# including no-gate (its insertion is unconditional but MTU3D's object choice still needs decision >= 4).
MIN_SELECT_DECISION = 4


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def check_pins(extra=()):
    bad = {p: (sha(p), h) for p, h in list(PINS.items()) + list(extra) if sha(p) != h}
    assert not bad, ('pinned source drifted', bad)
    return dict(PINS)


def nav_config():
    cfg = json.loads((NAVABL / 'package_config.json').read_text())
    arms = json.loads((NAVABL / 'ablation_arms.json').read_text())
    assert cfg['code_sha256']['e1p1abl_worker_entry_v1.py'] == PINS[str(NAVABL / 'e1p1abl_worker_entry_v1.py')]
    assert cfg['code_sha256']['p1_proposals_abl.py'] == P1_PROPOSALS_ABL_SHA and cfg['mh_policy_patch_sha256'] == PINS[str(NAVABL / 'mh_policy_patch.py')]
    assert cfg['code_sha256']['scripts/mtu3d_objectnav_worker.py'] == PINS[str(WORKER)] and Path(cfg['code_root']) == CODE
    assert arms['ws_catalog_sha256'] == PINS[str(WS_BANK / 'ws_catalog.json')]
    for name, a in ARMS.items():
        if a['nav_arm'] is None:
            continue
        ab = arms['arms'][a['nav_arm']]
        for k, v in a['expect'].items():
            assert ab.get(k) == v, (name, k, ab.get(k), v)
        assert cfg['arms'][a['nav_arm']]['ablation'] == ab, name
    return cfg, arms


def _entry():
    p = NAVABL / 'e1p1abl_worker_entry_v1.py'
    raw = p.read_bytes(); assert hashlib.sha256(raw).hexdigest() == PINS[str(p)]
    return raw.decode(), ast.parse(raw)


def _module_calls(tree, name):
    out = []
    for node in tree.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and node.value.func.id == name:
            out.append(node.value)
    return out


def raw_patch_strings():
    """(old, new) of the two abl_raw replace_once() calls of the pinned entry (memory policy in _merge; policy reset in reset())."""
    _, tree = _entry()
    calls = [c for c in _module_calls(tree, 'replace_once')]
    pairs = [(ast.literal_eval(c.args[0]), ast.literal_eval(c.args[1])) for c in calls]
    raw = [p for p in pairs if 'maximum_points' in p[0] or 'reset_stream_session' in p[0]]
    assert len(raw) == 2 and 'Even deterministic sampling' in raw[0][0] and 'Raw RGB-D has no hidden' in raw[1][0], [p[0][:60] for p in pairs]
    return raw


def nav_block():
    """the code block the pinned entry inserts before `model.stage2_runner = stage2_runner` (nav3r_p1_control, NAV3R_WrongScene)."""
    _, tree = _entry()
    calls = [c for c in _module_calls(tree, 'patch') if ast.literal_eval(c.args[0]) == '    model.stage2_runner = stage2_runner\n']
    assert len(calls) == 1
    return textwrap.dedent(ast.literal_eval(calls[0].args[1]))


def _segments(src, names):
    tree = ast.parse(src)
    segs = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            segs[node.name] = ast.get_source_segment(src, node)
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id in names:
            segs[node.targets[0].id] = ast.get_source_segment(src, node)
    missing = set(names) - set(segs)
    assert not missing, missing
    return segs


def _exec(src, ns, label):
    code = compile(src, f'<{label}>', 'exec', flags=__future__.annotations.compiler_flag, dont_inherit=True)
    exec(code, ns)


def load_nav_controls(p1c):
    """nav3r_p1_control (closure var NAV3R_P1C bound here) and NAV3R_WrongScene, verbatim from the pinned entry."""
    import torch
    segs = _segments(nav_block(), ('nav3r_p1_control', 'NAV3R_WrongScene'))
    ns = dict(torch=torch, hashlib=hashlib, json=json, np=np, NAV3R_P1C=p1c, __name__='nav_controls')
    for k in ('nav3r_p1_control', 'NAV3R_WrongScene'):
        _exec(segs[k], ns, f'e1p1abl_worker_entry_v1:{k}')
    return ns


def load_coord_control():
    """apply_pre_ptv3_coordinate_control + helpers, verbatim from the pinned worker (called l.5620 in ensure_decision_point_cache)."""
    import torch
    from typing import Any, Mapping
    src = WORKER.read_bytes(); assert hashlib.sha256(src).hexdigest() == PINS[str(WORKER)]
    names = ('clone_tensor_container', 'PRE_PTV3_COORDINATE_CONTROL_MODES', '_deterministic_derangement', 'apply_pre_ptv3_coordinate_control')
    segs = _segments(src.decode(), names)
    ns = dict(torch=torch, hashlib=hashlib, Any=Any, Mapping=Mapping, __name__='coord_control')
    for k in names:
        _exec(segs[k], ns, f'mtu3d_objectnav_worker:{k}')
    return ns


def load_raw_namespace(memory_policy, check_policy=True):
    """CumulativeRawRGBD of the pinned worker + the pinned abl_raw patches + the pinned mh_policy_patch HELPERS (NAV3R_MH,
    _MH_OFF, mh_protect_update) in one namespace, exactly as the patched nav worker module had them."""
    import math
    from typing import Any
    import cv2
    mp = NAVABL / 'mh_policy_patch.py'
    mh = _load_by_path('abl_mh_policy_patch', mp, PINS[str(mp)])
    if check_policy:  # tests only pass check_policy=False (non-deployed budget to exercise the trimming)
        assert {k: v for k, v in memory_policy.items() if k != 'name'} == mh.POLICY_SPECS[memory_policy['name']]
    ns = dict(np=np, cv2=cv2, math=math, Any=Any, __name__='raw_rgbd')
    _exec(mh.HELPERS % json.dumps(dict(memory_policy)), ns, 'mh_policy_patch:HELPERS')
    src = WORKER.read_bytes(); assert hashlib.sha256(src).hexdigest() == PINS[str(WORKER)]
    cls = _segments(src.decode(), ('CumulativeRawRGBD',))['CumulativeRawRGBD']
    whole = src.decode()
    for old, new in raw_patch_strings():
        assert whole.count(old) == 1 and cls.count(old) == 1, 'abl_raw patch anchor must lie inside CumulativeRawRGBD exactly once'
        cls = cls.replace(old, new)
    _exec(cls, ns, 'mtu3d_objectnav_worker:CumulativeRawRGBD+abl_raw')
    return ns


def _load_by_path(name, path, pin):
    path = Path(path); raw = path.read_bytes(); assert hashlib.sha256(raw).hexdigest() == pin, (path, 'drifted')
    mod = sys.modules.get(name)
    if mod is not None:
        assert Path(mod.__file__).resolve() == path.resolve(), (name, mod.__file__, path)
        return mod
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location(name, str(path)); mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod; spec.loader.exec_module(mod)
    return mod


def load_abl_proposer_module():
    return _load_by_path('p1_proposals_abl', NAVABL / 'p1_proposals_abl.py', P1_PROPOSALS_ABL_SHA)


def instrument(obj, module, pin):
    """= bare_understanding_aabb_fix_e1p1_20261009_r1/cluster_diagnosis_r1/replay_clusters.instrument with the module pin as a
    parameter (the original hard-codes the p1_proposals.py pin): adds cluster-member export to a COPY of propose()."""
    raw = Path(module.__file__).read_bytes(); assert hashlib.sha256(raw).hexdigest() == pin
    tree = ast.parse(raw); cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'PointProposer')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'propose')
    method.body.insert(0, ast.parse('self._clusters_export = []').body[0]); n = 0
    for node in ast.walk(method):
        if isinstance(node, ast.For) and isinstance(node.target, ast.Name) and node.target.id == 'idx':
            assert ast.unparse(node.body[-1]).startswith('meta.append(')
            node.body.append(ast.parse('self._clusters_export.append((idx.copy(), pts.copy()))').body[0]); n += 1
    assert n == 1; method.name = '_instrumented_propose'
    ns = dict(module.__dict__); exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])), '<cluster-export>', 'exec'), ns)
    obj.propose = types.MethodType(ns['_instrumented_propose'], obj)


def nogate_proposers(rt, nav_cfg):
    """shadow (instrumented) + reference no-gate proposers: p1_proposals_abl.PointProposer with the abl_nogate p1 spec."""
    mod = load_abl_proposer_module()
    spec = dict(nav_cfg['arms']['abl_nogate']['p1'])
    assert spec['theta_q'] == 0.0 and spec['persist'] == 1 and spec['compare_mtu3d'] is False
    comp = rt.c['p1']
    for k in ('pointsem_checkpoint', 'verifier_checkpoint', 'calibration_json'):
        assert spec[k] == comp[k]['path'], (k, spec[k], comp[k]['path'])  # same trained components as the deployed read-out
    assert float(spec['tau']) == float(comp['tau']) and int(spec['minpts']) == int(comp['minpts']) and int(spec['max_proposals']) == int(comp['max_proposals'])
    base = mod.PointProposer(spec, rt.device)
    assert base.theta_q == 0.0 and base.persist == 1 and base.compare_mtu3d is False and base.platt_a == float(comp['platt']['a']) and base.platt_b == float(comp['platt']['b'])
    out = {name: copy.copy(base) for name in ('shadow', 'reference')}  # shared head / verifier, own _streak (as replay_actual's copies)
    for p in out.values():
        p._streak = None
    instrument(out['shadow'], mod, P1_PROPOSALS_ABL_SHA)
    return out, mod


def deployed_proposers(rt, inst_module):
    """= replay_actual.py init(): copies of the read-out proposer with the deployed gate theta .6 / persist 2 / radius 1."""
    out = {}
    for name in ('shadow', 'reference'):
        obj = copy.copy(rt.proposer); obj.theta_q = .6; obj.persist = 2; obj.persist_radius = 1.; obj._streak = None; out[name] = obj
    inst_module.instrument(out['shadow'], rt.PP)
    return out


def nn_map_indices(prepared, locs):
    """mh_policy_patch.protect_hook_code realignment (nav): nearest prepared agent coordinate of every encoded location ->
    prepare source index (the map index).  Returns (map indices, max NN distance)."""
    from scipy.spatial import cKDTree
    dm, perm = cKDTree(np.asarray(prepared['agent_coord'], np.float32)).query(np.asarray(locs, np.float32), k=1)
    return np.asarray(prepared['source_indices'], np.int64)[perm], float(np.max(dm)) if len(dm) else 0.0


def head_prob(proposer, feats, gi):
    """= the nav protect hook's _prob (mh_policy_patch / e1p1abl entry): softmax(head) of the goal class, chunks of 131072."""
    import torch
    with torch.no_grad():
        return torch.cat([torch.softmax(proposer.head(feats[i:i + 131072].to(proposer.device).float()), -1)[:, gi] for i in range(0, int(feats.shape[0]), 131072)]).float().cpu().numpy()


def encode_decisions(z_counts):
    """nav cache-reuse rule (worker ensure_decision_point_cache: re-encode only when point_cache_dirty, i.e. after a COMMITTED
    update): e[d] = d if decision d's inflow holds >= 1 committed merge (or d is the first decision with a cache), else e[d-1].
    z_counts: {decision: number of committed merges in its inflow file} for the decisions that have an inflow file."""
    out = {}; last = None
    for d in sorted(z_counts):
        if last is None or z_counts[d] > 0:
            last = d
        out[d] = last
    return out


def jsonl(p):
    p = Path(p)
    return [json.loads(l) for l in p.open() if l.endswith('\n') and l.strip()] if p.exists() else []
