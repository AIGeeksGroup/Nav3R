"""CPU tests of the EXT360 understanding ablation read-out (no GPU, read-only on everything outside this package).
Usage: python tests/test_cpu_abl.py OUT_JSON [--full-capture]   (OUT_JSON must not exist; inside this package)"""
import hashlib
import json
import sys
import textwrap
import time
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
H = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(H))
import abl_common as A  # noqa: E402

RES = {}


def test(fn):
    t0 = time.time()
    try:
        out = fn(); RES[fn.__name__] = dict(passed=True, seconds=round(time.time() - t0, 2), detail=out)
    except Exception as e:  # noqa: BLE001
        import traceback
        RES[fn.__name__] = dict(passed=False, error=traceback.format_exc()[-3000:])
    return fn


@test
def pins_and_nav_config():
    A.check_pins(); cfg, arms = A.nav_config()
    return dict(nav_arms=sorted(arms['arms']), priority=arms['priority'])


@test
def verbatim_extraction():
    raw = (A.NAVABL / 'e1p1abl_worker_entry_v1.py').read_text()
    segs = A._segments(A.nav_block(), ('nav3r_p1_control', 'NAV3R_WrongScene'))
    for k, s in segs.items():
        assert textwrap.indent(s, '    ') in raw, k  # the exec'd text is the entry's text (4-space indent of the worker main scope)
    w = A.WORKER.read_text()
    for k, s in A._segments(w, ('clone_tensor_container', 'PRE_PTV3_COORDINATE_CONTROL_MODES', '_deterministic_derangement', 'apply_pre_ptv3_coordinate_control', 'CumulativeRawRGBD')).items():
        assert s in w, k
    pairs = A.raw_patch_strings()
    return dict(raw_patch_old_sha=[hashlib.sha256(o.encode()).hexdigest()[:16] for o, _ in pairs], nav_block_lines=A.nav_block().count('\n'))


@test
def feature_controls():
    import torch
    out = {}
    f = torch.randn(1000, 1088).half()
    for mode in ('ptv3_zero', 'feature_shuffle', 'none'):
        ctl = A.load_nav_controls(mode)['nav3r_p1_control']
        c = {'highres_backbone_features': f, 'highres_point_locs': torch.zeros(1000, 3)}
        a = ctl(c, 'ab' * 32, 7); b = ctl(c, 'ab' * 32, 7)
        assert torch.equal(a['highres_backbone_features'], b['highres_backbone_features'])
        if mode == 'ptv3_zero':
            assert not a['highres_backbone_features'].any() and a['highres_backbone_features'].dtype == torch.float16
        elif mode == 'feature_shuffle':
            g = torch.Generator(device='cpu'); g.manual_seed(int(hashlib.sha256(('fshuf|%s|%d' % ('ab' * 32, 7)).encode()).hexdigest()[:15], 16))
            perm = torch.randperm(1000, generator=g)
            assert torch.equal(a['highres_backbone_features'], f[perm])
            c8 = ctl(c, 'ab' * 32, 8)['highres_backbone_features']; assert not torch.equal(c8, a['highres_backbone_features'])
            assert torch.equal(torch.sort(a['highres_backbone_features'][:, 0].float())[0], torch.sort(f[:, 0].float())[0])
        else:
            assert a is c
        out[mode] = True
    return out


@test
def coordinate_control():
    import torch
    ns = A.load_coord_control(); fn = ns['apply_pre_ptv3_coordinate_control']
    n = 500; rng = np.random.default_rng(0)
    coord = torch.tensor(rng.normal(size=(n, 3)), dtype=torch.float32)
    pi = dict(coord=coord, grid_coord=torch.floor(coord / 0.02).int(), agent_coord=coord.clone(), feat=torch.randn(n, 9), batch=torch.zeros(n, dtype=torch.long), offset=torch.tensor([n]))
    ident = f"VBzV5z6i1WS|{'cd' * 32}|decision=3|points={n}"
    a, au = fn(pi, mode='pre_ptv3_axis_scramble', identity=ident); b, _ = fn(pi, mode='pre_ptv3_axis_scramble', identity=ident)
    assert all(torch.equal(a[k], b[k]) for k in ('coord', 'grid_coord', 'agent_coord'))
    assert torch.equal(a['feat'], pi['feat']) and au['input_feature_tensor_exact']
    for ax in range(3):  # per-axis derangement: same value multiset, no fixed point
        assert torch.equal(torch.sort(a['coord'][:, ax])[0], torch.sort(coord[:, ax])[0])
        assert not bool((a['coord'][:, ax] == coord[:, ax]).any())
    c2, _ = fn(pi, mode='pre_ptv3_axis_scramble', identity=ident.replace('decision=3', 'decision=4')); assert not torch.equal(c2['coord'], a['coord'])
    return dict(changed_fraction=au['coordinate_changed_fraction'])


@test
def raw_map_patch_and_protection():
    import cv2
    spec = dict(kind='protect', cap=131072, tau_keep=0.9, budget=16384, name='M5t09')
    ns = A.load_raw_namespace(spec); R = ns['CumulativeRawRGBD']; MH = ns['NAV3R_MH']
    rng = np.random.default_rng(1)
    img = rng.integers(0, 255, (640, 360, 3), dtype=np.uint8)
    assert np.array_equal(cv2.resize(img, (360, 640), interpolation=cv2.INTER_AREA), img), 'same-size INTER_AREA resize must be the identity'
    # below the cap the patched class is the unpatched class: compare with a hand-made unpatched namespace
    import ast as _ast, math
    from typing import Any
    src = A._segments(A.WORKER.read_text(), ('CumulativeRawRGBD',))['CumulativeRawRGBD']
    ns0 = dict(np=np, cv2=cv2, math=math, Any=Any); A._exec(src, ns0, 'unpatched')
    r1 = R(maximum_points=131072, voxel_m=0.03, sensor_hfov_degrees=42.0, pixel_stride=2); r0 = ns0['CumulativeRawRGBD'](maximum_points=131072, voxel_m=0.03, sensor_hfov_degrees=42.0, pixel_stride=2)
    pose = np.eye(4, dtype=np.float32)
    for k in range(3):
        depth = rng.uniform(0.3, 6.0, (640, 360)).astype(np.float32); pose[:3, 3] = [0.1 * k, 0, 0]
        r1.update([img], depth, pose, None, None, commit_point_map=True); r0.update([img], depth, pose, None, None, commit_point_map=True)
    assert np.array_equal(r1.points, r0.points) and np.array_equal(r1.colors, r0.colors) and r1.step == r0.step == 3
    # stride-2 sampling only: values outside [::2, ::2] never matter
    d2 = depth.copy(); d2[1::2, :] = np.nan; d2[:, 1::2] = 7.7; i2 = img.copy(); i2[1::2] = 0
    ra = R(maximum_points=131072, voxel_m=0.03, sensor_hfov_degrees=42.0, pixel_stride=2); rb = R(maximum_points=131072, voxel_m=0.03, sensor_hfov_degrees=42.0, pixel_stride=2)
    ra.update([img], depth, pose, None, None); rb.update([i2], d2, pose, None, None)
    assert np.array_equal(ra.points, rb.points) and np.array_equal(ra.colors, rb.colors)
    # over the cap: protected voxels first, then most recent (abl_raw patch), protected set from mh_protect_update
    small = R(maximum_points=2000, voxel_m=0.03, sensor_hfov_degrees=42.0, pixel_stride=2); small.reset(); assert MH['protected'] == {}
    small.update([img], rng.uniform(0.6, 4.0, (640, 360)).astype(np.float32), np.eye(4, dtype=np.float32), None, None)
    keep_idx = np.arange(0, len(small.points), 7); ns['mh_protect_update'](small.points, keep_idx, np.full(len(keep_idx), 0.95), small.step)
    prot_keys = set(MH['protected'])
    p2 = np.eye(4, dtype=np.float32); p2[:3, 3] = [3.0, 0, 0]
    small.update([img], rng.uniform(0.6, 4.0, (640, 360)).astype(np.float32), p2, None, None)
    kept = set(ns['_mh_vkeys'](small.points, 0.03).tolist())
    assert len(small.points) == 2000 and prot_keys <= kept, 'protected voxels must survive eviction'
    small.reset(); assert MH['protected'] == {} and len(small.points) == 0
    return dict(protected=len(prot_keys))


@test
def protect_update_equivalence():
    sys.path.insert(0, str(A.READOUT)); import und_readout_common as U  # noqa: E402  (read-only import)
    spec = dict(kind='protect', cap=131072, tau_keep=0.9, budget=50, name='M5t09')
    ns = A.load_raw_namespace(spec, check_policy=False)
    rng = np.random.default_rng(2)
    st = U.MapState(dict(spec)); pts = rng.uniform(-3, 3, (400, 3)).astype(np.float32)
    st.merge(pts, rng.integers(0, 255, (400, 3), dtype=np.uint8), rng.uniform(0, 1, 400).astype(np.float32), np.eye(4, dtype=np.float32))
    for k in range(5):
        idx = rng.integers(0, len(st.points) + 20, 300); p = rng.uniform(0, 1, 300)
        st.update_protection(idx, p); ns['mh_protect_update'](st.points, idx, p, st.step)
        assert st.protected == ns['NAV3R_MH']['protected'], k
    return dict(protected=len(st.protected))


@test
def wrong_scene_donors():
    ns = A.load_nav_controls('wrong_scene_1')
    out = {}
    cat = json.loads((A.WS_BANK / 'ws_catalog.json').read_text())['categories']
    for rank in (1, 2, 3):
        ws = ns['NAV3R_WrongScene'](str(A.WS_BANK / 'ws_catalog.json'), A.PINS[str(A.WS_BANK / 'ws_catalog.json')], rank)
        e = ws.donor('ef' * 32, 'chair'); e2 = ws.donor('ef' * 32, 'chair'); assert e is e2
        pkg = ws.substitute(None, np.eye(4, dtype=np.float32), 'VBzV5z6i1WS', 'ef' * 32, 99, 'chair')
        assert ws.last['donor_decision'] == min(99, len(e['decisions']) - 1) and len(pkg['point_cloud_world']) == ws.last['n_points']
        out[rank] = ws.last
    assert len({out[r]['donor_identity'] for r in out}) == 3
    return out


@test
def nogate_proposer_cpu():
    import torch
    mod = A.load_abl_proposer_module(); cfg, _ = A.nav_config(); spec = dict(cfg['arms']['abl_nogate']['p1'])
    p = mod.PointProposer(spec, torch.device('cpu')); assert p.theta_q == 0.0 and p.persist == 1 and p.compare_mtu3d is False
    import copy
    s = copy.copy(p); A.instrument(s, mod, A.P1_PROPOSALS_ABL_SHA)
    rng = np.random.default_rng(3); n = 4000
    feats = torch.tensor(rng.normal(size=(n, 1088)), dtype=torch.float16); locs = torch.tensor(rng.uniform(-2, 2, (n, 3)), dtype=torch.float32)
    ql = torch.tensor(rng.uniform(-2, 2, (1, 5, 6)), dtype=torch.float32); real = torch.tensor([[True, True, False, False, False]])
    args = (dict(highres_backbone_features=feats, highres_point_locs=locs), np.eye(4, dtype=np.float32), 'chair', dict(query_locs=ql, real_obj_pad_masks=real), [5.0, 4.0, 0, 0, 0], False)
    w1, a1 = s.propose(*args, episode_identity='x', decision_index=5); w2, a2 = p.propose(*args, episode_identity='x', decision_index=5)
    assert w1 == w2 and a1 == a2
    return dict(reason=a1['reason'], n_proposals=a1['n_proposals'])


@test
def encode_decision_rule_capture():
    """the cache-reuse rule against the capture: inflow reference pose == decision_last_view_pose of e(d), all decisions."""
    import glob
    sys.path.insert(0, str(A.READOUT)); sys.path.insert(0, str(H)); import ext_common as EXT  # noqa: E402
    info, sel, payload, idx = EXT.route_index('ext360')
    full = '--full-capture' in sys.argv
    ids = sorted(idx) if full else sorted(idx)[:24]
    n = bad = reuse = 0
    for ident in ids:
        e = idx[ident]; counts = {}; poses = {}
        for dec, row in e['pairs'].items():
            if row['pair']['inflow_path'] is None:
                continue
            with np.load(row['pair']['inflow_path']) as z:
                counts[int(dec)] = int(len(z['update_steps'])); poses[int(dec)] = np.array(z['reference_pose_c2w_opengl'], np.float32)
        ed = A.encode_decisions(counts)
        for d, x in ed.items():
            dp = np.asarray(e['pairs'][x]['support']['decision_last_view_pose_c2w'], np.float64).reshape(4, 4).astype(np.float32)
            n += 1; bad += int(not np.array_equal(dp, poses[d])); reuse += int(x != d)
    assert bad == 0, (bad, n)
    return dict(episodes=len(ids), decisions=n, reused_cache_decisions=reuse, full=full)


if __name__ == '__main__':
    out = Path(sys.argv[1]).resolve(); assert H in out.parents and not out.exists()
    ok = all(v['passed'] for v in RES.values())
    out.write_text(json.dumps(dict(passed=ok, tests=RES), indent=1))
    print(json.dumps({k: v['passed'] for k, v in RES.items()}, indent=1)); print('ALL PASSED' if ok else 'FAILURES')
    for k, v in RES.items():
        if not v['passed']:
            print(k, v['error'])
    sys.exit(0 if ok else 1)
