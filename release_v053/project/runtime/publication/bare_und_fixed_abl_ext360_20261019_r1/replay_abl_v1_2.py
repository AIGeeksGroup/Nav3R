"""v1.2 (2026-10-19): = replay_abl_v1_1.py + every_pairs() restricted to the episodes validated in each run's newest every_validation
record (rows of an OOM-interrupted, re-captured episode are ignored).
--- v1.1 docstring ---
EXT360 fixed-trajectory understanding ablations - EVERY arm read-out v1.1 (2026-10-19): = replay_abl.py (sha b45702e3...) with the
patches of build/build_readout_every_v1_1.py: only --arm every; the every-branch comparison of the re-capture natives with the
original head cache is a recorded diagnostic (every_natives_v1_1.diagnose, row field every_native_diag), never an error (lead
decision after und_every_chunk0004_g7: the read-out feeds the ORIGINAL natives to P1 and the rows, so native agreement is diagnostic
only for EVERY).  Gating of the re-capture itself is validate_every_v1_1 (newest every_validation_*.json of each run).
--- v1 docstring ---
EXT360 fixed-trajectory understanding ablations (2026-10-19): per-arm deployment replay.

= copy of bare_understanding_actual_clusters_ext360_20261011_r1/replay_actual.py (sha 22bfb5f8..., the published read-out)
with ONE extra argument --arm.  The sha-pinned original R4 (bare_redo_und_readout_20261007_r1/r4_proposal_replay_v1_1.py) is
loaded unchanged and driven through the same five hooks (Runtime.__init__, U.route_index, U.slot_decisions, U.commit_inflow,
protect_update); M0 replay + sha/step/count checks, the adopted-policy (M5t09) map, the high-res M0 check and the slot / GT
logic are R4's own.  The arm only changes what the deployed P1 (theta .6, persist 2, radius 1, rule D off) sees and how the
M5 protected set is updated, mirroring the navigation ablation worker (bare_paper_ablations_20261012_r2/
e1p1abl_worker_entry_v1.py + mh_policy_patch.py; code taken by ast from the pinned files, see abl_common.py):

  nav3r_repro  published path (reproducibility check; PTv3 is nondeterministic run to run).
  nogate       p1_proposals_abl.PointProposer, abl_nogate spec (theta 0, persist 1, compare_mtu3d False); map as deployed.
  ptv3z/fshuf  nav3r_p1_control (verbatim) on the encoded cache right after encoding: P1 and the M5 protection read the
               controlled features (nav: _feats = p1_cache[...]); fshuf seed = sha256("fshuf|identity|decision") as nav.
  coord        worker apply_pre_ptv3_coordinate_control (verbatim, mode pre_ptv3_axis_scramble) between to_torch and the
               PTv3 forward of the adopted package; identity string = f"{scene}|{identity}|decision={e}|points={N}" with e
               the decision at which the nav worker would have (re-)encoded (cache reuse rule below); M5 protection via the
               nav nearest-neighbour realignment (unscrambled prepared agent coords queried with the scrambled locations).
  ws1..3       NAV3R_WrongScene (verbatim) donor package (decision index e, reference pose = the cache pose) encoded with
               the adopted preprocessing; no M5 protection update (nav skips it for wrong_scene).
  raw          CumulativeRawRGBD + abl_raw patches (verbatim) fed with the re-rendered, sha-verified frames of every ZPlusM
               commit attempt (bare_und_ext360_rawframes_20261019_r1) in step order up to each decision step, each attempt
               followed by the worker's 128-voxel preflight (min_points=1) and rollback on failure; the raw cache is
               re-encoded with the raw arm's own cache pose (last decision with an accepted raw update); M5 protection on
               the raw map via mh_protect_update (verbatim) with NN realignment.
  every        the committed merges come from the every_observation re-capture (bare_und_route_ext360_every_20261019_r1,
               same route asserted); MTU3D natives (candidates / logits) fed to P1 and written to the row are the ORIGINAL
               capture's head cache, after a per-decision equality check of the candidate set and max |diff| <= EVERY_TOL
               (per array; the newest every_validation_<ts>.json of each run must be validated).
Cache reuse rule (worker ensure_decision_point_cache): PTv3 is re-encoded only when point_cache_dirty (a COMMITTED update since
the last encode); otherwise the previous cache (and its reference pose / decision index) is reused.  R4 already re-encodes the
recorded cache pose (inflow reference pose); the decision index e(d) of that encode is derived from the inflow merge counts
(abl_common.encode_decisions) and checked against the pose: inflow reference pose == decision_last_view_pose of e(d).
Cluster export (panel states with point_selected): selected_world + selected_indices only (the published encoded_world copy is
dropped for storage; score_actual.py reads selected_world only).  Outputs only inside this package."""
import argparse
import collections
import dataclasses
import glob
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
H = Path(__file__).resolve().parent; P = H.parent
sys.path.insert(0, str(H))
import ext_common as EXT  # noqa: E402  (byte copy of the published ext_common.py)
import abl_common as A  # noqa: E402
import every_natives_v1_1 as EN  # noqa: E402  (v1.1)

PIN = '8b0d41fa23c08bd5719e758a0d495d713c58cc5197e6582c3d089a4586c0fe79'
EVERY_TOL = {'query_locs_mtu3d': 1e-4, 'baseline_ground_logits': 1e-3, 'baseline_decision_logits': 1e-3}  # = validate_every_v1.NATIVE_TOL


def sha(p):
    return A.sha(p)


VALIDATORS = {}  # v1.1: run dir -> validation record used


def every_pairs(pattern):
    """(identity, decision) -> same-state pair of the every_observation re-capture (validated runs only)."""
    out = {}; runs = {}; VALIDATORS.clear()
    for d in sorted(Path(x) for x in glob.glob(pattern)):
        vs = sorted(d.glob('every_validation_*.json'), key=lambda q: int(q.stem.split('_')[-1]))
        if not vs or json.loads(vs[-1].read_text()).get('validated') is not True:  # newest validation of the run decides
            continue
        VALIDATORS[str(d)] = dict(file=vs[-1].name, validator=(json.loads(vs[-1].read_text()).get('every') or {}).get('validator', 'every_v1'), sha256=A.sha(vs[-1]))
        valid_ids = {i for i, v in ((json.loads(vs[-1].read_text()).get('every') or {}).get('per_episode') or {}).items() if v.get('validated') is True}
        VALIDATORS[str(d)]['validated_identities'] = len(valid_ids)
        for row in A.jsonl(d / 'rollout/paired_evaluation.jsonl'):
            k = (row['pair']['episode_identity_sha256'], int(row['pair']['decision_index']))
            if k[0] not in valid_ids:
                continue  # v1.2: unfinished / unvalidated episode of this run (re-captured elsewhere after an OOM)
            assert k not in out, ('duplicate every pair', k)
            out[k] = row['pair']; runs[k[0]] = str(d)
    return out, runs


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument('--out', required=True); ap.add_argument('--route', required=True, choices=['ext360']); ap.add_argument('--panel', required=True)
    ap.add_argument('--arm', required=True, choices=sorted(A.ARMS))
    ap.add_argument('--rawframes', default=str(A.RAWFRAMES / 'frames_r1'), help='comma-separated rawframes dirs in priority order')
    ap.add_argument('--every-runs', default=str(A.EVERYPKG / 'runs/*_chunk*'))
    args, rest = ap.parse_known_args()
    arm = args.arm; spec = A.ARMS[arm]; kind = spec['kind']
    assert arm == 'every', 'replay_abl_v1_1 is the EVERY-arm read-out only (other arms: frozen replay_abl.py)'
    route = EXT.use_route(args.route); assert '--runs' not in rest and '--out' not in rest
    sys.argv = [sys.argv[0], '--out', args.out, '--runs', route['runs']] + rest
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '5' and sha(A.R4) == PIN
    A.check_pins(); nav_cfg, _ = A.nav_config()
    assert sha(args.panel) == A.PINS[str(A.PANEL)], 'panel must be the published EXT360 panel'
    out = Path(args.out).resolve(); assert H in out.parents, 'outputs only inside this package'; assert not out.exists(); out.mkdir(parents=True); (out / 'clusters').mkdir()
    sys.dont_write_bytecode = True; sys.path.insert(0, str(A.R4.parent))
    spec_i = importlib.util.spec_from_file_location('cluster_instrument', A.INST); inst = importlib.util.module_from_spec(spec_i); spec_i.loader.exec_module(inst)
    spec_m = importlib.util.spec_from_file_location('original_r4', A.R4); mod = importlib.util.module_from_spec(spec_m); spec_m.loader.exec_module(mod)
    torch = mod.torch
    panel = json.loads(Path(args.panel).read_text()); wanted = {(p['identity'], p['decision']) for p in panel}; ctx = dict(episode_summaries=[])
    oi = mod.Runtime.__init__; oidx = mod.U.route_index; osl = mod.U.slot_decisions; oc = mod.U.commit_inflow; op = mod.protect_update
    log = (out / 'deployment.jsonl').open('x'); elog = (out / 'arm_episodes.jsonl').open('x')
    meta = dict(arm=arm, kind=kind, nav_arm=spec['nav_arm'], pins=A.PINS, script_sha256=sha(__file__), abl_common_sha256=sha(A.__file__), ext_common_sha256=sha(EXT.__file__),
                rawframes=args.rawframes if kind == 'raw' else None, every_runs=args.every_runs if kind == 'every' else None, min_select_decision=A.MIN_SELECT_DECISION,
                every_tol=EVERY_TOL if kind == 'every' else None, argv=sys.argv)
    every = None
    if kind == 'every':
        every, every_runs = every_pairs(args.every_runs); meta['every_pairs'] = len(every); meta['every_episodes'] = len(every_runs)
        meta['every_validations'] = dict(VALIDATORS); meta['every_native_role'] = 'diagnostic (v1.1)'
    (out / 'arm_meta.json').write_text(json.dumps(meta, indent=1))

    def init(rt, *a, **kw):
        oi(rt, *a, **kw); ctx['rt'] = rt
        ad = mod.U.policy_spec(rt.c, 'adopted'); ctx['ad_cfg'] = rt.cfg(ad)
        if kind == 'nogate':
            props, pmod = A.nogate_proposers(rt, nav_cfg); ctx['pp'] = pmod
        else:
            props = A.deployed_proposers(rt, inst); ctx['pp'] = rt.PP
        ctx.update(props)
        if kind == 'feature':
            ctx['ctl'] = A.load_nav_controls(nav_cfg['arms'][spec['nav_arm']]['ablation']['p1_control'])['nav3r_p1_control']
        elif kind == 'ws':
            ns = A.load_nav_controls(nav_cfg['arms'][spec['nav_arm']]['ablation']['p1_control'])
            ctx['ws'] = ns['NAV3R_WrongScene'](str(A.WS_BANK / 'ws_catalog.json'), A.PINS[str(A.WS_BANK / 'ws_catalog.json')], spec['rank'])
        elif kind == 'coord':
            ctx['coord'] = A.load_coord_control()['apply_pre_ptv3_coordinate_control']
        elif kind == 'raw':
            mp = nav_cfg['arms']['abl_raw']['memory_policy']
            assert {k: v for k, v in mp.items()} == {k: v for k, v in ad.items()}, ('abl_raw memory policy != adopted read-out policy', mp, ad)
            ctx['rawns'] = A.load_raw_namespace(mp)

    def index(*a, **kw):
        v = oidx(*a, **kw); ctx['identities'] = {id(e): i for i, e in v.items()}
        if kind == 'every':
            for ident, e in v.items():
                for dec in list(e['pairs']):
                    ep = every.get((ident, dec))
                    if ep is None:
                        continue  # episode not (yet) in a validated every run -> R4 fails it at the sha check below
                    row = dict(e['pairs'][dec]); pair = dict(row['pair'])
                    pair['orig_inflow_path'] = pair['inflow_path']; pair['orig_cache_path'] = pair['cache_path']; pair['orig_cache_sha256'] = pair['cache_sha256']
                    for k in ('inflow_path', 'inflow_sha256', 'inflow_tx_path', 'inflow_tx_sha256'):
                        pair[k] = ep[k]
                    pair['every_cache_path'] = ep['cache_path']; pair['every_cache_sha256'] = ep['cache_sha256']
                    row['pair'] = pair; e['pairs'][dec] = row
        return v

    def flush_episode():
        s = ctx.pop('episode_state', None)
        if s is not None:
            if kind == 'raw' and 'raw' in ctx:
                rs = ctx['raw']; s.update(raw_stats=dict(rs['stats']), raw_attempts_applied=int(rs['next']), raw_points_final=int(len(rs['obj'].points)),
                                          raw_protected_final=len(ctx['rawns']['NAV3R_MH']['protected']),
                                          raw_attempts_expected=int(sum(int(a_['step']) <= rs['steps'][-1] for a_ in rs['attempts'])))
            elog.write(json.dumps(s, allow_nan=False) + '\n'); elog.flush()

    def slots(e, *a, **kw):
        flush_episode()
        ident = ctx['identities'][id(e)]
        ctx.update(identity=ident, scene=e['scene'], category=e['category'], episode=e)
        ctx['shadow']._streak = None; ctx['reference']._streak = None
        st = dict(identity=ident, arm=arm, decisions=e['n_decisions'])
        if kind in ('ws', 'coord'):
            counts = {}
            for dec, row in e['pairs'].items():
                pth = row['pair']['inflow_path']
                if pth is not None:
                    with np.load(pth) as z_:
                        counts[int(dec)] = int(len(z_['update_steps']))
            ctx['enc_dec'] = A.encode_decisions(counts); st['encode_decisions'] = {str(k): v for k, v in ctx['enc_dec'].items()}
        if kind == 'raw':
            ctx['raw'] = raw_episode(e, ident); st['raw_attempts'] = len(ctx['raw']['attempts']); st['raw_frames_source'] = ctx.pop('episode_state_raw_source')
        ctx['episode_state'] = st
        return osl(e, *a, **kw)

    # ---------------- raw arm ----------------
    def raw_episode(e, ident):
        s = None
        for d in [Path(x) for x in args.rawframes.split(',') if x]:  # priority order: first source with a validated record wins
            jp = d / f'{ident}.json'
            if jp.exists() and json.loads(jp.read_text()).get('validated') is True:
                s = json.loads(jp.read_text()); break
        assert s is not None, ('no validated rawframes record in any source', ident[:12], args.rawframes)
        assert s['identity'] == ident and s['frames_sha256'] == sha(d / f'{ident}.npz'), ('rawframes record / frames mismatch', ident[:12])
        ctx['episode_state_raw_source'] = dict(dir=str(d), source=s.get('source', 'standalone_render'), frames_sha256=s['frames_sha256'])
        with np.load(d / f'{ident}.npz') as z_:
            fz = {k: np.array(z_[k]) for k in ('depth_s2', 'rgb_s2', 'poses', 'steps')}  # decompress once per episode
        assert len(fz['steps']) == len(s['attempts']) == len(fz['depth_s2']) == len(fz['rgb_s2']) == len(fz['poses'])
        rec = e['record']; steps = [int(x['step']) for x in rec['decision_trace']]
        assert [int(a_['step']) for a_ in s['attempts']] == sorted(int(a_['step']) for a_ in s['attempts'])
        raw = ctx['rawns']['CumulativeRawRGBD'](maximum_points=131072, voxel_m=0.03, sensor_hfov_degrees=42.0, pixel_stride=2)
        raw.reset()  # patched reset clears NAV3R_MH protected / prep_src / prep_agent (episode boundary, as the worker)
        assert ctx['rawns']['NAV3R_MH']['protected'] == {}
        return dict(obj=raw, attempts=s['attempts'], frames=fz, next=0, steps=steps, ref_pose=None, dirty=False, enc_decision=None,
                    shape=tuple(s['frame_shape']), stats=collections.Counter(), zacc=[])

    def raw_apply(rs, k):
        a_ = rs['attempts'][k]; raw = rs['obj']; h, w = rs['shape']
        depth = np.zeros((h, w), np.float32); depth[0::2, 0::2] = rs['frames']['depth_s2'][k]
        rgb = np.zeros((h, w, 3), np.uint8); rgb[0::2, 0::2] = rs['frames']['rgb_s2'][k]
        pose = rs['frames']['poses'][k].astype(np.float32)
        assert int(rs['frames']['steps'][k]) == int(a_['step'])
        prev = (raw.points, raw.colors, raw.confidence, raw.observation_count, raw.last_observed_step, raw.step)
        try:  # = update_point_branch (raw source, commit_point_map=True): update, 128-voxel preflight, rollback on any error
            raw.update([rgb], depth, pose, None, None, commit_point_map=True)
            pkg = {'point_cloud_world': raw.points, 'point_colors_uint8': raw.colors, 'point_confidence': raw.confidence,
                   'point_observation_count': raw.observation_count, 'point_age': raw.age}
            cfg = ctx['ad_cfg']
            prepared = ctx['rt'].prepare(pkg, sim3_reconstruction_to_habitat=np.eye(4, dtype=np.float32), reference_camera_c2w_opengl=pose,
                                         config=dataclasses.replace(cfg, min_points=1), normal_neighbors=16)
            tv = int(prepared['metadata']['output_voxels'])
            if tv < cfg.min_points:
                raise ValueError(f'Only {tv} trusted voxels remain; at least {cfg.min_points} are required')
            rs['dirty'] = True; rs['stats']['accepted'] += 1
        except Exception as err:  # noqa: BLE001  (worker: except Exception -> rollback)
            raw.points, raw.colors, raw.confidence, raw.observation_count, raw.last_observed_step, raw.step = prev
            rs['stats']['rolled_back'] += 1; rs['stats']['rb:' + (type(err).__name__ + ': ' + str(err))[:60]] += 1
        if a_['zplusm'] == 'accepted':
            rs['zacc'].append(pose)

    def raw_advance(rs, dec, z):
        sd = rs['steps'][dec]; n0 = len(rs['zacc'])
        while rs['next'] < len(rs['attempts']) and int(rs['attempts'][rs['next']]['step']) <= sd:
            raw_apply(rs, rs['next']); rs['next'] += 1
        # alignment check: the ZPlusM-accepted attempts applied for this decision are exactly this inflow's committed merges
        newp = np.asarray(rs['zacc'][n0:], np.float32).reshape(-1, 4, 4); zp = np.asarray(z['update_poses'], np.float32).reshape(-1, 4, 4)
        if newp.shape != zp.shape or not np.array_equal(newp, zp):
            raise mod.U.ReplayError(f'raw attempts != inflow committed merges at decision {dec}: {len(newp)} vs {len(zp)}')
        if rs['dirty'] and len(rs['obj'].points):
            rs['ref_pose'] = np.asarray(ctx['episode']['pairs'][dec]['support']['decision_last_view_pose_c2w'], np.float64).reshape(4, 4).astype(np.float32)
            rs['enc_decision'] = dec; rs['dirty'] = False

    def commit(states, name, z, *a, **kw):
        ctx['z'] = z; res = oc(states, name, z, *a, **kw)
        if kind == 'raw':
            raw_advance(ctx['raw'], int(z['decision_index']), z)
        return res

    def natives(z, dec):
        if kind != 'every':
            return (np.asarray(z['query_locs_mtu3d'], np.float32), np.asarray(z['real_obj_mask'], bool), np.asarray(z['baseline_ground_logits'], np.float32),
                    np.asarray(z['baseline_decision_logits'], np.float32), None)
        pair = ctx['episode']['pairs'][dec]['pair']
        hc = EXT.head_natives(dict(pair, cache_path=pair['orig_cache_path'], cache_sha256=pair['orig_cache_sha256']), dec)
        diff = EN.diagnose(z, hc)  # v1.1: recorded diagnostic, never an error
        return (np.asarray(hc['query_locs_mtu3d'], np.float32), np.asarray(hc['real_obj_mask'], bool), np.asarray(hc['baseline_ground_logits'], np.float32),
                np.asarray(hc['baseline_decision_logits'], np.float32), diff)

    def check_enc_pose(dec, zpose):
        ed = ctx['enc_dec'][dec]
        dp = np.asarray(ctx['episode']['pairs'][ed]['support']['decision_last_view_pose_c2w'], np.float64).reshape(4, 4).astype(np.float32)
        if not np.array_equal(dp, zpose):
            raise mod.U.ReplayError(f'cache reuse rule broken at decision {dec}: inflow reference pose != decision {ed} pose')
        return ed

    def protect(st, enc, prob):
        rt = ctx['rt']; z = ctx['z']; dec = int(z['decision_index']); ident = ctx['identity']; cat = ctx['category']; gi = A.GOAL_CATS.index(cat)
        zpose = np.asarray(z['reference_pose_c2w_opengl'], np.float32)
        ql, real, raw_l, dl, ndiff = natives(z, dec)
        info = {}; pose = zpose; action = ('orig',); feats = locs_t = locs = None; enc_fail = None
        if kind in ('deployed', 'nogate', 'every'):
            feats, locs_t, locs = enc['feats'], enc['locs_t'], enc['locs']
        elif kind == 'feature':
            c2 = ctx['ctl']({'highres_backbone_features': enc['feats'], 'highres_point_locs': enc['locs_t']}, ident, dec)
            feats, locs_t, locs = c2['highres_backbone_features'], enc['locs_t'], enc['locs']
            pc = A.head_prob(ctx['shadow'], feats, gi); mi, dmax = A.nn_map_indices(enc['prepared'], locs)
            assert dmax == 0.0, ('NN realignment must be exact without a coordinate control', dmax)
            action = ('nn', mi, pc); info.update(p1_control=nav_cfg['arms'][spec['nav_arm']]['ablation']['p1_control'])
        elif kind == 'coord':
            ed = check_enc_pose(dec, zpose)
            pi = rt.to_torch(enc['prepared'], device=rt.device)
            pi, audit = ctx['coord'](pi, mode='pre_ptv3_axis_scramble', identity=f"{ctx['scene']}|{ident}|decision={ed}|points={len(pi['batch'])}")
            with torch.inference_mode():
                cache = rt.enc.encode_frozen_backbone(pi); torch.cuda.synchronize()
            feats, locs_t = cache['highres_backbone_features'], cache['highres_point_locs']; assert feats.dtype == torch.float16
            locs = locs_t.detach().float().cpu().numpy()
            pc = A.head_prob(ctx['shadow'], feats, gi); mi, dmax = A.nn_map_indices(enc['prepared'], locs)
            action = ('nn', mi, pc); info.update(encode_decision=ed, nn_dmax=dmax, coord_control=dict(audit))
        elif kind == 'ws':
            ed = check_enc_pose(dec, zpose)
            pkg = ctx['ws'].substitute(None, zpose, ctx['scene'], ident, ed, cat)
            e2 = rt.encode(pkg, zpose, ctx['ad_cfg']); info.update(encode_decision=ed, ws_donor=dict(ctx['ws'].last))
            if e2['ok']:
                feats, locs_t, locs = e2['feats'], e2['locs_t'], e2['locs']
            else:
                enc_fail = e2.get('reason')
            action = ('skip',)
        elif kind == 'raw':
            rs = ctx['raw']; raw = rs['obj']
            info.update(raw_points=int(len(raw.points)), raw_step=int(raw.step), raw_encode_decision=rs['enc_decision'], raw_attempts_applied=int(rs['next']),
                        raw_stats=dict(rs['stats']), raw_protected=len(ctx['rawns']['NAV3R_MH']['protected']))
            if rs['ref_pose'] is None or not len(raw.points):
                enc_fail = 'raw_map_empty'
            else:
                pose = rs['ref_pose']
                pkg = {'point_cloud_world': raw.points, 'point_colors_uint8': raw.colors, 'point_confidence': raw.confidence,
                       'point_observation_count': raw.observation_count, 'point_age': raw.age}
                e2 = rt.encode(pkg, pose, ctx['ad_cfg'])
                if e2['ok']:
                    feats, locs_t, locs = e2['feats'], e2['locs_t'], e2['locs']
                    pc = A.head_prob(ctx['shadow'], feats, gi); mi, dmax = A.nn_map_indices(e2['prepared'], locs)
                    assert dmax == 0.0, dmax
                    action = ('raw', mi, pc)
                else:
                    enc_fail = e2.get('reason')
            if action[0] != 'raw':
                action = ('skip',)
        rec = dict(identity=ident, decision=dec, arm=arm, map_sha=st.sha(), package_sha=enc['package_sha'], native_query_locs_mtu3d=ql.tolist(),
                   native_real_obj_mask=real.tolist(), native_ground_logits=raw_l.tolist(), native_decision_logits=dl.tolist(), arm_info=info)
        if ndiff is not None:
            rec['every_native_diag'] = ndiff
        if enc_fail is not None:
            rec.update(same_input_equal=True, winner=None, point_selected=False, audit=dict(reason='arm_encode_failed', error=enc_fail), p1_points=0)
        else:
            argv = (dict(highres_backbone_features=feats, highres_point_locs=locs_t), pose, cat, dict(query_locs=torch.tensor(ql)[None], real_obj_pad_masks=torch.tensor(real)[None]), raw_l.tolist(), False)
            kw = dict(episode_identity=ident, decision_index=dec)
            w, a = ctx['shadow'].propose(*argv, **kw); rw, ra = ctx['reference'].propose(*argv, **kw)
            assert w == rw and a == ra, 'instrument changes original selection'
            rec.update(same_input_equal=True, winner=w, point_selected=w is not None and dec >= A.MIN_SELECT_DECISION, audit=a, p1_points=int(len(locs)))
            if (ident, dec) in wanted and rec['point_selected']:
                export = ctx['shadow']._clusters_export; assert len(export) == len(a['proposals'])
                idx, points = export[a['winner']]; world = ctx['pp'].agent_to_world(locs, pose)
                assert len(idx) == w['n'] and np.array_equal(world[idx], points)
                dest = out / 'clusters' / f'{ident}_{dec:04d}.npz'; assert not dest.exists()
                np.savez_compressed(dest, selected_world=points, selected_indices=idx)
                rec.update(cluster_path=str(dest), cluster_sha256=sha(dest), n_selected=len(points))
        log.write(json.dumps(rec, allow_nan=False) + '\n'); log.flush()
        if action[0] == 'orig':
            return op(st, enc, prob)
        if action[0] == 'nn':
            st.update_protection(action[1], action[2])
        elif action[0] == 'raw':
            ctx['rawns']['mh_protect_update'](ctx['raw']['obj'].points, action[1], action[2], ctx['raw']['obj'].step)
        return None

    mod.Runtime.__init__ = init; mod.U.route_index = index; mod.U.slot_decisions = slots; mod.U.commit_inflow = commit; mod.protect_update = protect
    try:
        mod.main()
    finally:
        flush_episode(); log.close(); elog.close()


if __name__ == '__main__':
    main()
