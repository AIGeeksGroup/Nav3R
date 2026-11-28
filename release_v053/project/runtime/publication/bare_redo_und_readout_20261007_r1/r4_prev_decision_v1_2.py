"""R4 add-on v1.2 (build-readout, 2026-10-08; user decision: primary = raw MTU3D + P1 vs raw MTU3D, PointProposer persistence).
Computes ONLY what the persist = 2 acceptance rule needs and R4 v1.1 does not have: the P1 proposals at the decision BEFORE
each slot state d (d >= --min-slot-index, d - 1 not itself a slot state), for M0 and the adopted memory policy.

Same replay as R4 v1.1, code reused by import (r4_proposal_replay_v1_1: Runtime = deployed preprocessing / encoder / S1 /
PointProposer, clusters_deployed, protect_update, inflow_logits_sha; und_readout_common_v1_1: strict committed-inflow replay,
completion-file run resolution):
  * every decision: inflow / tx sha == pair row, commit_inflow (M0 + adopted, strict steps, rolled-back merges as v1.1),
    M0 map sha / step / count == recorded (else the episode is a replay failure);
  * adopted 'protect' policy: encode + protected-set update at every inflow decision before the last slot state (as R4 v1.1);
  * at a needed previous decision: M0 (+ adopted, encoding shared when the packages are equal) -> deployed
    PointProposer.propose (rule_d_fired=False; the persistence state of the deployed class is NOT used: persist = 1 in the
    proposer, the streak is evaluated in R5 v1.2) -> rows with full-precision proposal centres, q, P_raw; M0 high-res count
    == recorded; cluster membership re-checked against the deployed proposals;
  * at every slot state: 'slotcheck' rows comparing this replay's M0 / adopted map sha256 with the R4 v1.1 slot row
    (M0 must be equal - deterministic; adopted equality reported: the protected set depends on the nondeterministic PTv3
    probabilities, so the adopted map can drift between two replays).
Rows: <out>/prev_shardKK.jsonl (kind prev | slotcheck | decision, episode marker last, attempt ids as R4).  Usage:
  CUDA_VISIBLE_DEVICES=5 python r4_prev_decision_v1_2.py --components components.json --r4 runs/r4_v1_1 --out DIR [--runs GLOB] [--shard k --nshards n]
"""
import argparse, glob, json, os, sys, time, uuid
from pathlib import Path
import numpy as np
import torch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import und_readout_common_v1_1 as U  # noqa: E402
import r4_proposal_replay_v1_1 as R4M  # noqa: E402

SCHEMA = 'nav3r-und-readout-r4prev/v1.2'


def prev_proposals(rt, encd, prob, pose, goal, z):
    """deployed propose (rule D off, proposer persist = 1) + verbatim cluster check; centres kept at full precision."""
    p1 = rt.c['p1']
    ql = np.asarray(z['query_locs_mtu3d'], np.float32); real = np.asarray(z['real_obj_mask'], bool); raw = np.asarray(z['baseline_ground_logits'], np.float32)
    _, aud = rt.proposer.propose({'highres_backbone_features': encd['feats'], 'highres_point_locs': encd['locs_t']}, pose, goal,
                                 dict(query_locs=torch.tensor(ql)[None], real_obj_pad_masks=torch.tensor(real)[None]), raw.tolist(), False)
    world = rt.PP.agent_to_world(encd['locs'], pose)
    allc, reason, n_tau = R4M.clusters_deployed(prob, world, float(p1['tau']), int(p1['minpts']), float(p1['vox'])); kept = allc[:int(p1['max_proposals'])]
    mine = [(int(len(idx)), round(float(prob[idx].mean()), 6)) for idx in kept]; theirs = [(int(m['n']), round(float(m['mean_p']), 6)) for m in aud['proposals']]
    if mine != theirs or (not kept and aud['reason'] != reason):
        raise RuntimeError(f'cluster mismatch vs deployed propose: {mine[:3]} / {reason} vs {theirs[:3]} / {aud["reason"]}')
    props = [dict(rank=k, q=float(m['q']), n=int(m['n']), mean_p=float(m['mean_p']), center=[float(x) for x in m['center_habitat']]) for k, m in enumerate(aud['proposals'])]
    return dict(reason=aud['reason'], n_clusters_all=len(allc), n_kept=len(kept), best_q=aud.get('best_q'), best_raw_logit=aud.get('best_raw_logit'),
                p_raw_best=aud.get('p_raw_best'), proposals=props)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--components', required=True); ap.add_argument('--r4', required=True, help='R4 v1.1 output dir (slot rows used for the slot set and the map-sha cross-check)')
    ap.add_argument('--out', required=True); ap.add_argument('--runs', default=str(U.ROUTE / 'runs/*_chunk*'))
    ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshards', type=int, default=1); ap.add_argument('--episodes', default='')
    ap.add_argument('--min-slot-index', type=int, default=4, help='previous decisions are computed for slot states d >= this (acceptance needs d >= 4)')
    a = ap.parse_args()
    U.check_gpu_env(); torch.set_num_threads(8)
    comp = U.load_components(a.components)
    eps4, slot4, _, metas4 = U.load_r4(a.r4)
    if not metas4 or any(m['components_sha256'] != comp['_sha256'] or m.get('schema') != 'nav3r-und-readout-r4/v1.1' for m in metas4):
        raise RuntimeError('R4 v1.1 output was not produced with these components (or is not v1.1)')
    rt = R4M.Runtime(comp, torch.device('cuda'))
    ref_spec = U.policy_spec(comp, 'reference'); ad_spec = U.policy_spec(comp, 'adopted'); ad_name = ad_spec['name']
    specs = {'M0': ref_spec}
    if ad_name != 'M0':
        specs[ad_name] = ad_spec
    cfgs = {k: rt.cfg(s) for k, s in specs.items()}
    selection, _ = U.load_selection()
    idx = U.route_index(sorted(glob.glob(a.runs)), selection)
    idents = sorted(idx) if not a.episodes else [e for e in sorted(idx) if e in set(a.episodes.split(','))]
    idents = [e for k, e in enumerate(idents) if k % a.nshards == a.shard]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fpath = out / f'prev_shard{a.shard:02d}.jsonl'
    done = {x['identity'] for x in U.jsonl(fpath) if x.get('kind') == 'episode'}
    meta = dict(schema=SCHEMA, components=comp['_path'], components_sha256=comp['_sha256'], adopted=ad_name, runs=a.runs, r4=a.r4, min_slot_index=a.min_slot_index,
                shard=a.shard, nshards=a.nshards, episodes=len(idents), started=time.time(), script_sha256=U.sha256_file(__file__),
                r4_module_sha256=U.sha256_file(U.PKG / 'r4_proposal_replay_v1_1.py'), common_sha256=U.sha256_file(U.PKG / 'und_readout_common.py'),
                common_v1_1_sha256=U.sha256_file(U.PKG / 'und_readout_common_v1_1.py'), cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                run_resolution=dict(U.RESOLUTION))
    (out / f'meta_shard{a.shard:02d}.json').write_text(json.dumps(meta, indent=1))
    fo = open(fpath, 'a', encoding='utf-8', newline='\n')
    for ident in idents:
        if ident in done:
            continue
        e = idx[ident]; rec = e['record']; attempt = uuid.uuid4().hex[:12]; t_ep = time.time()
        slots = set(U.slot_decisions(e)); goal = str(rec.get('object_category', e['category'])).strip().lower()
        assert goal == e['category'] and goal in U.GOAL_CATS
        gi = U.GOAL_CATS.index(goal); last_slot = max(slots) if slots else -1
        prev_need = {d - 1: d for d in sorted(slots) if d >= max(1, a.min_slot_index) and (d - 1) not in slots}
        states = {k: U.MapState(s) for k, s in specs.items()}; invalid = {}
        rows = []; ep = dict(kind='episode', schema=SCHEMA, attempt=attempt, identity=ident, run_dir=e['run_dir'], completion=e['completion'], n_decisions=e['n_decisions'],
                             slots=sorted(slots), prev_needed=sorted(prev_need), m0_ok=True, m0_fail=None, highres_mismatch=[], rolled_back_merges=0, policy_dependent=[],
                             invalid={}, n_encode=0, n_shared=0, slot_map_equal={k: 0 for k in specs}, slot_map_checked=0, error=None, r4_v1_1_attempt=(eps4.get(ident) or {}).get('attempt'))
        stop_at = max([last_slot] + list(prev_need))
        try:
            for dec in range(e['n_decisions']):
                if dec > stop_at:
                    break   # nothing after the last slot state / needed previous decision can matter (merges continue only for the M0 control up to here)
                pair = e['pairs'][dec]['pair']
                base = dict(schema=SCHEMA, attempt=attempt, identity=ident, decision=dec, inflow=pair['inflow_path'] is not None)
                z = None
                if pair['inflow_path'] is not None:
                    if U.sha256_file(pair['inflow_path']) != pair['inflow_sha256'] or U.sha256_file(pair['inflow_tx_path']) != pair['inflow_tx_sha256']:
                        raise RuntimeError(f'inflow / tx file changed after capture: {pair["inflow_path"]}')
                    z = np.load(pair['inflow_path']); t = np.load(pair['inflow_tx_path'])
                    assert int(z['decision_index']) == dec and str(z['goal_category']).strip().lower() == goal
                    res = U.commit_inflow(states, 'M0', z, t, invalid)
                    ep['rolled_back_merges'] += res['rolled_back_merges']; ep['policy_dependent'] += res['policy_dependent']
                    base.update(m0_sha_ok=res['ref_sha_ok'], inflow_sha256=pair['inflow_sha256'])
                    if not (res['ref_sha_ok'] and res['ref_count_ok']):
                        ep['m0_ok'] = False; ep['m0_fail'] = dec; rows.append(dict(base, kind='decision', error='M0 sha/step/count mismatch')); break
                if dec in slots and pair['inflow_path'] is not None:   # map cross-check with the R4 v1.1 replay
                    ep['slot_map_checked'] += 1; chk = {}
                    for name in specs:
                        r = slot4.get((ident, dec, name)); mine_sha = states[name].sha() if name not in invalid else None
                        chk[name] = dict(r4_v1_1=None if r is None else r.get('map_sha256'), here=mine_sha, equal=bool(r is not None and r.get('map_sha256') == mine_sha))
                        ep['slot_map_equal'][name] += int(chk[name]['equal'])
                    rows.append(dict(base, kind='slotcheck', maps=chk))
                if z is None:
                    if dec in prev_need:
                        for name in specs:
                            rows.append(dict(base, kind='prev', for_slot=prev_need[dec], policy=name, has_cloud=False, reason='no_point_cache', proposals=[]))
                    continue
                pose = np.asarray(z['reference_pose_c2w_opengl'], np.float32)
                need = list(specs) if dec in prev_need else []
                if ad_name in specs and specs[ad_name]['kind'] == 'protect' and dec < last_slot and ad_name not in need:
                    need.append(ad_name)
                enc_by = {}; m0_pkg = None
                for name in need:
                    if name in invalid:
                        continue
                    pkg, n_coarse = states[name].package(); psha = U.package_sha(pkg); shared = False
                    if name != 'M0' and 'M0' in enc_by and psha == m0_pkg and U.prep_max_points(specs[name]) == U.prep_max_points(specs['M0']):
                        enc_by[name] = enc_by['M0']; shared = True; ep['n_shared'] += 1
                    else:
                        enc_by[name] = rt.encode(pkg, pose, cfgs[name]); ep['n_encode'] += 1
                    if name == 'M0':
                        m0_pkg = psha
                    enc_by[name] = dict(enc_by[name], shared=shared, package_sha=psha)
                if 'M0' in enc_by:
                    em = enc_by['M0']; em['highres_ok'] = bool(em['ok'] and int(z['highres_point_count']) == len(em['locs']) == em['n_prepared'])
                    if not em['highres_ok']:
                        ep['highres_mismatch'].append(dec)
                probs = {name: rt.prob(enc['feats'], gi) for name, enc in enc_by.items() if enc['ok'] and not enc['shared']}
                for name, enc in enc_by.items():
                    if enc['shared'] and enc['ok']:
                        probs[name] = probs['M0']
                if dec in prev_need:
                    for name in specs:
                        row = dict(base, kind='prev', for_slot=prev_need[dec], policy=name, inflow_logits_sha256=R4M.inflow_logits_sha(z))
                        if name in invalid:
                            row.update(has_cloud=False, reason='policy_invalid', proposals=[]); rows.append(row); continue
                        enc = enc_by[name]
                        row.update(shared_encoding=enc['shared'], package_sha256=enc['package_sha'], map_sha256=states[name].sha())
                        if name == 'M0':
                            row.update(highres_recorded=int(z['highres_point_count']), highres_ok=enc['highres_ok'])
                        if not enc['ok']:
                            row.update(has_cloud=False, reason=enc['reason'], error=enc['error'], proposals=[]); rows.append(row); continue
                        row.update(has_cloud=True, **prev_proposals(rt, enc, probs[name], pose, goal, z)); rows.append(row)
                for name, st in states.items():
                    if st.kind == 'protect' and name not in invalid and name in enc_by and enc_by[name]['ok']:
                        R4M.protect_update(st, enc_by[name], probs[name])
                del enc_by, probs
                torch.cuda.empty_cache()
        except U.ReplayError as err:
            ep['m0_ok'] = False; ep['error'] = f'ReplayError: {err}'[:300]
        ep['invalid'] = dict(invalid); ep['seconds'] = round(time.time() - t_ep, 1); ep['peak_gib'] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
        fo.write(''.join(json.dumps(r, allow_nan=False) + '\n' for r in rows + [ep])); fo.flush()
        print(json.dumps(dict(identity=ident[:12], prev=len(prev_need), m0_ok=ep['m0_ok'], slot_map_equal=ep['slot_map_equal'], checked=ep['slot_map_checked'],
                              encodes=ep['n_encode'], seconds=ep['seconds'], peak_gib=ep['peak_gib'])), flush=True)
    fo.close()
    print(json.dumps(dict(done=len(idents), seconds=round(time.time() - meta['started'], 1))))


def load_prev(prev_dir):
    """accepted add-on blocks (attempt == episode marker attempt): prev rows keyed (identity, decision, policy), slotcheck rows, markers."""
    rows = []
    for f in sorted(Path(prev_dir).glob('prev_shard*.jsonl')):
        rows += U.jsonl(f)
    eps = {}
    for x in rows:
        if x.get('kind') == 'episode':
            if x['identity'] in eps:
                raise RuntimeError(f'two add-on episode markers for {x["identity"][:12]}')
            eps[x['identity']] = x
    prev, checks = {}, {}
    for x in rows:
        ep = eps.get(x['identity'])
        if ep is None or ep['attempt'] != x['attempt']:
            continue
        if x['kind'] == 'prev':
            k = (x['identity'], int(x['decision']), x['policy'])
            if k in prev:
                raise RuntimeError(f'duplicate prev row {k}')
            prev[k] = x
        elif x['kind'] == 'slotcheck':
            checks[(x['identity'], int(x['decision']))] = x
    metas = [json.loads(p.read_text()) for p in sorted(Path(prev_dir).glob('meta_shard*.json'))]
    return eps, prev, checks, metas


if __name__ == '__main__':
    main()
