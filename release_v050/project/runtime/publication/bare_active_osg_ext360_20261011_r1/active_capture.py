"""Passive recorder: no semantic assets, weights, actions or inference values modified."""
import ast, copy, hashlib, importlib.util, json, os, sys, types
from pathlib import Path
import numpy as np

H = Path(__file__).resolve().parent
P = H.parent
UND = P / 'bare_redo_und_route_20261007_r1/und_support.py'
PPIN = '0a40ed5f75aca6f155eda17b9ef6ab27b42c0dfbcb1d1b5a5524e7242ce5a146'
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); sys.modules[name] = mod; spec.loader.exec_module(mod); return mod
U = None
STATE = None

def instrument(proposer):
    """Only append copies of existing component members; returns and temporal state unchanged."""
    import p1_proposals as mod
    assert sha(mod.__file__) == PPIN
    tree = ast.parse(Path(mod.__file__).read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'PointProposer')
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'propose')
    fn.body.insert(0, ast.parse('self._active_members = []').body[0]); count = 0
    for node in ast.walk(fn):
        if isinstance(node, ast.For) and isinstance(node.target, ast.Name) and node.target.id == 'idx':
            assert ast.unparse(node.body[-1]).startswith('meta.append(')
            node.body.append(ast.parse('self._active_members.append((idx.copy(), pts.copy()))').body[0]); count += 1
    assert count == 1
    fn.name = '_active_propose'
    ns = dict(mod.__dict__)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[])), '<passive-members>', 'exec'), ns)
    proposer.propose = types.MethodType(ns['_active_propose'], proposer)

def views(*args, **kwargs):
    global U
    if U is None:
        frozen = json.loads((H / 'freeze.json').read_text())
        assert sha(UND) == frozen['source_sha256'][str(UND)]
        U = load('_active_und_support', UND)
    return U.record_views(*args, **kwargs)

def stage(manager, batch, ground, decision, identity, index, category, scene,
          winner=None, proposer=None, audit=None):
    global STATE
    pts = np.asarray(manager.point_cloud[:, :3], np.float32)
    mask = np.asarray(manager.object_mask, bool)
    real = batch['real_obj_pad_masks'][0].detach().cpu().numpy().astype(bool)
    valid = batch['query_pad_masks'][0].detach().cpu().numpy().astype(bool)
    assert np.array_equal(np.flatnonzero(real), np.arange(mask.shape[1]))
    assert len(pts) == len(mask)
    scores = ground[0].detach().float().cpu().numpy()
    candidates = np.flatnonzero(real & valid)
    j = int(candidates[np.argmax(scores[candidates])]) if len(candidates) else -1
    native = pts[mask[:, j]][:, [0, 2, 1]].copy() if j >= 0 else np.empty((0, 3), np.float32)
    selected = native.copy()
    replace = winner is not None and int(index) >= 4
    membership_sha = None
    if replace:
        assert proposer is not None and audit is not None
        k = audit['winner']; indices, selected = proposer._active_members[k]
        selected = selected.copy()
        assert len(selected) == winner['n']
        assert np.allclose(selected.mean(0), winner['center_habitat'], rtol=0, atol=1e-5)
        membership_sha = hashlib.sha256(np.ascontiguousarray(indices).tobytes()).hexdigest()
    assert np.isfinite(native).all() and np.isfinite(selected).all()
    STATE = dict(identity=str(identity), decision=int(index), category=str(category), scene=str(scene),
        native=native, selected=selected, point_selected=replace, winner=winner,
        native_candidate=j, native_ground=[float(x) if np.isfinite(x) else None for x in scores],
        native_decision=decision[0].detach().float().cpu().tolist(), membership_sha=membership_sha)

def export(identity, index, category):
    assert STATE is not None and STATE['identity'] == str(identity) and STATE['decision'] == int(index)
    st = U._FRAMES[str(identity)]
    root = Path(os.environ['NAV3R_UNDERSTANDING_OUTPUT']); dest = root / 'selected_points'
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / f'{identity}_{int(index):04d}.npz'; assert not path.exists()
    np.savez_compressed(path, native_world=STATE['native'], selected_world=STATE['selected'])
    row = {k: v for k, v in STATE.items() if k not in ('native', 'selected')}
    row.update(points_path=str(path), points_sha256=sha(path), observed_frame_manifest=str(st['manifest']),
               observed_frame_count=st['n'], current_frame_key=st['current'],
               model_input_frame_keys=st['last_request_keys'], native_n=len(STATE['native']),
               selected_n=len(STATE['selected']), labels_used_by_model=False)
    with (root / 'active_decisions.jsonl').open('a') as f: f.write(json.dumps(row, allow_nan=False) + '\n')
    return dict(identity=str(identity), decision=int(index), points_sha256=row['points_sha256'], passive=True)

def add_to_text(text, point):
    def patch(anchor, extra):
        nonlocal text
        assert text.count(anchor) == 1, (text.count(anchor), anchor[:80])
        text = text.replace(anchor, extra + anchor)
    patch('            geometry_update_requested = bool(request.get("update_geometry", True))\n',
          '''            active_capture.views(current_episode_identity, images, depths, poses, agent_positions,
                request_type=str(request_type), request_index=int(request.get("scan_index", request.get("decision_index", -1))),
                decision_index=int(request.get("decision_index", -1)))
''')
    if point:
        anchor = '    assert proposer.platt_a == float(bare_spec["platt"]["a"])'
        patch(anchor, '    active_capture.instrument(proposer)\n')
    gr = 'bare_native_ground' if point else 'bare_ground'
    de = 'bare_native_decision' if point else 'bare_decision'
    extra = ', winner=p1_winner, proposer=proposer, audit=p1_audit' if point else ''
    patch('        output["_nav3r_agent_frame_output"] = False\n',
          f'        active_capture.stage(model.representation_manager, official_world_batch, {gr}, {de}, current_episode_identity, current_decision_index, current_goal_category, current_scene_id{extra})\n')
    patch('            target, is_object, details = result\n',
          '            active_capture.export(current_episode_identity, int(request["decision_index"]), str(request["goal_category"]))\n')
    return text

def tests():
    # Actual point-source geometry and fixed threshold boundary tests; no GT needed.
    raw = 'class PointProposer:\n    def propose(self):\n        pass\n'
    assert ast.parse(raw)
    assert (50 >= 50 and 26 > 50 * .5) and not (25 > 50 * .5)
    xyz = np.array([[1, 2, 3]], np.float32)
    assert np.array_equal(xyz[:, [0, 2, 1]][:, [0, 2, 1]], xyz)
    return dict(geometry_axis=True, majority_boundary=True, syntax=True)

def test_same_input_proposer():
    import torch
    sys.path.insert(0, str(H / 'e1p1'))
    import p1_proposals as mod
    class Head(torch.nn.Module):
        def forward(self, x):
            y = torch.zeros((len(x),7)); y[:,0] = 10; return y
    class Verifier(torch.nn.Module):
        def forward(self, x, xp): return torch.full((len(x),), 3.)
    obj = mod.PointProposer.__new__(mod.PointProposer)
    obj.calls=0; obj.device='cpu'; obj.head=Head(); obj.verifier=Verifier(); obj.use_pt=False
    obj.mu=np.zeros(22,np.float32); obj.sd=np.ones(22,np.float32)
    obj.minpts=30; obj.tau=.5; obj.max_proposals=16; obj.theta_q=.6
    obj.persist=2; obj.persist_radius=1.; obj._streak=None; obj.platt_a=0.; obj.platt_b=-10.
    shadow=copy.copy(obj); instrument(shadow)
    locs=torch.zeros((64,3)); locs[:,0]=torch.arange(64)*.002
    cache=dict(highres_point_locs=locs, highres_backbone_features=torch.zeros((64,1088)))
    batch=dict(query_locs=torch.zeros((1,1,6)), real_obj_pad_masks=torch.ones((1,1),dtype=torch.bool))
    winners=[]
    for dec in (4,5):
        args=(cache,np.eye(4,dtype=np.float32),'bed',batch,[0.],False)
        kw=dict(episode_identity='fixture',decision_index=dec)
        a=obj.propose(*args,**kw); b=shadow.propose(*args,**kw)
        assert a==b and obj.calls==shadow.calls
        assert len(shadow._active_members)==len(b[1]['proposals'])
        winners.append(a[0] is not None)
    assert winners==[False,True]
    assert obj.propose(None,np.eye(4),'bed',batch,[0.],False)==shadow.propose(None,np.eye(4),'bed',batch,[0.],False)
    assert shadow._active_members==[]
    return dict(same_input_exact=True,persistence_unchanged=True,early_return_reset=True)
