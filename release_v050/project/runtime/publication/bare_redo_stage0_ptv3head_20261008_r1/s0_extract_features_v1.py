"""Stage 0 (stage0-head, 2026-10-08), step 2: candidate-local PTv3 pooled features for every q-row decision
(PREREG_STAGE0_PTV3HEAD_ZH.md section 3).

Per q-row episode (qrows_v2_1.pt meta: source / run_dir / identity), all inflow files in decision order:
  inflow merges -> rollback-aware MapState M0 (p1v2_common, deployed LRU 131072) ; G1: replay sha == recorded map_sha256
  at EVERY inflow decision (hard error otherwise).
At each q-row decision:
  G2: inflow query_locs_mtu3d / real_obj_mask / baseline_ground_logits == q-row (max abs <= 1e-6, hard error)
  deployed preprocessing (DEPLOYED_ENV + DEPLOYED_PREP, normal_neighbors 16, reference pose = inflow reference_pose_c2w_opengl)
  -> for each encoder (frozen Sonata = primary, redo S1 backbone = secondary): deployed PTV3TokenEncoder construction
     (p1v2_common.ENCODER_KW) .encode_frozen_backbone (fp16 high-res cache; features and locs mutually consistent)
  -> candidate query_locs -> agent frame (deployed transform_mtu3d_hm3d_locations_to_agent_frame), query_valid = all
  -> deployed bind_highres_ptv3_to_candidates (default shells (0-0.5,32) (0.5-1.5,20) (1.5-3,12))
  -> deployed f3_head_infer.ptv3_pool (mean of local backbone features with mask & distance <= 1.5 m, fp16-rounded)
  -> stored for REAL candidates only (fp16 [n_real,1088] + valid), as f3_pack_decisions_v1 did.
  G3 (descriptive here, gated in the merge step): encoded point count vs recorded highres_point_count.
Writes only inside this package: features/shards/shard_KK.pt (+ .json stats, .jsonl per decision); crash-safe checkpoints
every 20 episodes (atomic), resume skips finished episodes.  mtu3d env, one GPU.
Usage: python s0_extract_features_v1.py --shard k --nshards n [--max-episodes N] [--out DIR]
"""
import sys
sys.dont_write_bytecode = True
import argparse, glob, hashlib, json, os, time
from pathlib import Path
import numpy as np
import torch

PKG = Path(__file__).resolve().parent
R = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime')
P = R / 'publication'
P1 = P / 'bare_redo_p1_20261007_r1'
HEAD = P / 'bare_redo_head_20261007_r1'
QROWS = HEAD / 'qrows/qrows_v2_1.pt'
S1_BACKBONE = P1 / 'runs/s1_ft_v2/best_backbone.pt'
SHA = dict(p1v2_common='7776b4a099712f1668774bb081311fb6166a349ded94b51dc9ad4a4ebd97b346',
           qrows='4f0affb274706e6daacc04a94f059275e20733c30bba179b00cb40678b66282e',
           s1_backbone='b3a40f6c3e21ac20d81cd83938a8d67c0f92111773829f605d63796af135c544',
           sonata='c5ced5acdae30d1c469713398073a866e25e6e414e23feed5dc025373657ac50',
           f3_head_infer='352eff5a486b18dc747fdfbefe02291c1597bc4dea60b6d505178dc0fb048411')


def sha256_file(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


assert sha256_file(P1 / 'p1v2_common.py') == SHA['p1v2_common']
assert sha256_file(PKG / 'f3_head_infer.py') == SHA['f3_head_infer']
sys.path.insert(0, str(P1))
import p1v2_common as C  # noqa: E402
sys.path.insert(0, str(PKG))
from f3_head_infer import ptv3_pool  # noqa: E402


def atomic_save(obj, path):
    tmp = path.with_name('tmp_' + path.name)
    torch.save(obj, tmp); os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshards', type=int, default=1)
    ap.add_argument('--max-episodes', type=int, default=0); ap.add_argument('--out', default=str(PKG / 'features/shards'))
    ap.add_argument('--threads', type=int, default=6); ap.add_argument('--det-check', type=int, default=2, help='first N q-row decisions of the shard: encode twice, report max abs diff')
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    C.set_deployed_env(); torch.set_num_threads(a.threads)
    sys.path[:0] = [str(R / 'ptv3/sonata'), str(C.CODE)]
    from nav3r.integration.sonata_bridge import prepare_sonata_from_sim3_aligned_navr1_package as prepare
    from nav3r.integration.ptv3_bridge import PTV3PreprocessConfig
    from nav3r.integration.ptv3_token_encoder import PTV3TokenEncoder, numpy_ptv3_to_torch
    from nav3r.integration.ptv3_candidate_local import bind_highres_ptv3_to_candidates, DEFAULT_LOCAL_SHELLS
    from nav3r.integration.mtu3d_ptv3_bridge import transform_mtu3d_hm3d_locations_to_agent_frame
    assert tuple(DEFAULT_LOCAL_SHELLS) == ((0.0, 0.5, 32), (0.5, 1.5, 20), (1.5, 3.0, 12)), DEFAULT_LOCAL_SHELLS
    assert sha256_file(C.SONATA) == SHA['sonata'] and sha256_file(S1_BACKBONE) == SHA['s1_backbone']
    device = torch.device('cuda')
    encs = {}
    for name in ('sonata', 's1'):
        enc = PTV3TokenEncoder.from_sonata_pretrained(checkpoint=str(C.SONATA), download_root=str(C.SONATA.parent), **C.ENCODER_KW).to(device).eval()
        if name == 's1':
            enc.backbone.load_state_dict(torch.load(S1_BACKBONE, map_location='cpu', weights_only=False)['state']); enc.eval()
        for p_ in enc.parameters(): p_.requires_grad_(False)
        encs[name] = enc
    cfg = PTV3PreprocessConfig(**dict(C.DEPLOYED_PREP, max_points=int(C.POLICIES['M0']['cap'])))
    Q = torch.load(QROWS, map_location='cpu', weights_only=False)
    assert Q['schema'] == 'nav3r-redo-qrows/v2' and not Q.get('smoke')
    roots = {s['name']: s['root'] for s in Q['provenance']['sources']}
    off = Q['offsets']
    eps = {}
    for m in Q['meta']:
        e = eps.setdefault(m['episode'], dict(source=m['source'], run_dir=m['run_dir'], rows={}))
        assert e['source'] == m['source'] and e['run_dir'] == m['run_dir'], m['episode']
        assert int(m['decision_index']) not in e['rows']
        e['rows'][int(m['decision_index'])] = int(m['decision_row'])
    idents = [e for k, e in enumerate(sorted(eps)) if k % a.nshards == a.shard]
    if a.max_episodes: idents = idents[:a.max_episodes]
    ck_path = out / f'shard_{a.shard:02d}.pt'; log_path = out / f'shard_{a.shard:02d}.jsonl'; stat_path = out / f'shard_{a.shard:02d}.json'
    state = torch.load(ck_path, weights_only=False) if ck_path.exists() else dict(features={}, done=[], stats=dict(n_inflow_decisions=0, m0_sha_ok=0, rollbacks=0, qrow_decisions=0,
                                                                                                                  qrow_missing_inflow=0, empty_map=0, hrc_equal=0, hrc_compared=0, det=[]))
    done = set(state['done']); feats = state['features']; S = state['stats']
    print(json.dumps(dict(shard=a.shard, episodes=len(idents), resume_done=len(done & set(idents)), device=str(device))), flush=True)
    logf = open(log_path, 'a'); t_all = time.time(); n_det = len(S['det'])
    for ei, ident in enumerate(idents):
        if ident in done: continue
        e = eps[ident]; rd = Path(roots[e['source']]) / 'runs' / e['run_dir']
        inflow = {int(os.path.basename(f)[:-4].rsplit('_', 1)[1]): f for f in glob.glob(str(rd / f'clouds/inflow_{ident}_*.npz'))}
        st = {'M0': C.MapState(C.POLICIES['M0'])}; t_ep = time.time(); ep_feats = {}; ep_logs = []
        for dec in sorted(inflow):
            z = np.load(inflow[dec]); C.apply_inflow(st, z); m0 = st['M0']
            S['n_inflow_decisions'] += 1
            if m0.sha() != str(z['map_sha256']):
                raise RuntimeError(f'G1 FAILED: M0 sha mismatch {ident[:12]} dec {dec}')
            S['m0_sha_ok'] += 1
            if dec not in e['rows']:
                continue
            k = e['rows'][dec]; s_, e_ = int(off[k]), int(off[k + 1]); n = e_ - s_
            ql = z['query_locs_mtu3d'].astype(np.float32); real = z['real_obj_mask'].astype(bool); gl = z['baseline_ground_logits'].astype(np.float32)
            g2 = (ql.shape == (n, 6) and real.shape == (n,) and bool((torch.from_numpy(real) == Q['real'][s_:e_]).all())
                  and float(np.abs(ql - Q['query_locs'][s_:e_].numpy()).max()) <= 1e-6 and float(np.abs(gl - Q['ground_logits'][s_:e_].numpy()).max()) <= 1e-6)
            if not g2:
                raise RuntimeError(f'G2 FAILED: inflow candidates != q-row {ident[:12]} dec {dec} row {k}')
            S['qrow_decisions'] += 1
            n_real = int(real.sum()); rec = dict(row=k, identity=ident[:16], decision=dec, n_cand=n, n_real=n_real, map_points=int(len(m0.points)), hrc=int(z['highres_point_count']))
            pkg = m0.package()
            if len(pkg['point_cloud_world']) == 0:
                S['empty_map'] += 1
                ep_feats[k] = dict(n_real=n_real, **{f'{nm}': torch.zeros((n_real, 1088), dtype=torch.float16) for nm in encs}, **{f'{nm}_valid': torch.zeros(n_real, dtype=torch.bool) for nm in encs})
                rec.update(empty_map=True); ep_logs.append(rec); continue
            pose = z['reference_pose_c2w_opengl'].astype(np.float32)
            t0 = time.perf_counter()
            prepared = prepare(pkg, sim3_reconstruction_to_habitat=np.eye(4, dtype=np.float32), reference_camera_c2w_opengl=pose, config=cfg, normal_neighbors=C.NORMAL_NEIGHBORS)
            t1 = time.perf_counter()
            qd = {'query_locs': torch.from_numpy(ql).to(device).unsqueeze(0)}
            transform_mtu3d_hm3d_locations_to_agent_frame(qd, torch.as_tensor(pose, dtype=torch.float32, device=device), keys=('query_locs',))
            qa = qd['query_locs']; qvalid = torch.ones((1, n), dtype=torch.bool, device=device); realt = torch.from_numpy(real).to(device)
            row = dict(n_real=n_real)
            for nm, enc in encs.items():
                reps = 2 if (nm == 'sonata' and n_det < a.det_check) else 1
                pooled_prev = None
                for rep in range(reps):
                    with torch.inference_mode():
                        cache = enc.encode_frozen_backbone(numpy_ptv3_to_torch(prepared, device=device))
                        assert cache['highres_backbone_features'].dtype == torch.float16 and cache['highres_backbone_features'].shape[1] == 1088
                        local = bind_highres_ptv3_to_candidates(cache, query_locs=qa, query_valid=qvalid)
                        pooled, valid = ptv3_pool(local)
                        sel = local['local_point_mask'][0].bool() & (local['local_point_distance'][0].float() <= 1.5)
                    if rep == 1:
                        S['det'].append(dict(row=k, max_abs_pooled_diff=float((pooled - pooled_prev).abs().max()), valid_equal=bool(torch.equal(valid, valid_prev)))); n_det += 1
                    pooled_prev, valid_prev = pooled, valid
                npts = int(len(cache['highres_point_locs']))
                row[nm] = pooled[realt].half().cpu(); row[f'{nm}_valid'] = valid[realt].bool().cpu()
                rec[f'{nm}_points'] = npts; rec[f'{nm}_valid_real'] = int(valid[realt].sum()); rec[f'{nm}_mean_pool_pts'] = round(float(sel[realt].sum(-1).float().mean()), 2) if n_real else 0.0
                del cache, local
            t2 = time.perf_counter()
            S['hrc_compared'] += 1; S['hrc_equal'] += int(rec['sonata_points'] == rec['hrc'])
            rec.update(points_equal_encoders=rec['sonata_points'] == rec['s1_points'], t_prepare=round(t1 - t0, 3), t_encode=round(t2 - t1, 3))
            ep_feats[k] = row; ep_logs.append(rec)
        for dec, k in e['rows'].items():
            if dec not in inflow:
                S['qrow_missing_inflow'] += 1
                n_real = int(Q['real'][int(off[k]):int(off[k + 1])].sum())
                ep_feats[k] = dict(n_real=n_real, missing_inflow=True, **{f'{nm}': torch.zeros((n_real, 1088), dtype=torch.float16) for nm in encs}, **{f'{nm}_valid': torch.zeros(n_real, dtype=torch.bool) for nm in encs})
                ep_logs.append(dict(row=k, identity=ident[:16], decision=dec, missing_inflow=True))
        S['rollbacks'] += st['M0'].n_rollbacks
        feats.update(ep_feats); done.add(ident); state['done'] = sorted(done)
        for r_ in ep_logs: logf.write(json.dumps(r_) + '\n')
        logf.flush()
        print(json.dumps(dict(ep=ei, identity=ident[:12], decisions=len(inflow), qrows=len(e['rows']), rollbacks=st['M0'].n_rollbacks, seconds=round(time.time() - t_ep, 1),
                              peak_gib=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2))), flush=True)
        if len(done) % 20 == 0:
            atomic_save(state, ck_path)
        torch.cuda.empty_cache()
    atomic_save(state, ck_path)
    S_out = dict(S, shard=a.shard, nshards=a.nshards, episodes=len(idents), episodes_done=len(done & set(idents)), rows=len(feats), seconds_this_run=round(time.time() - t_all, 1),
                 complete=len(done & set(idents)) == len(idents) and not a.max_episodes, script_sha256=sha256_file(Path(__file__).resolve()), input_sha256=SHA,
                 prep=dict(C.DEPLOYED_PREP, max_points=int(C.POLICIES['M0']['cap'])), env=C.DEPLOYED_ENV, encoder_kw=C.ENCODER_KW, shells=[list(s) for s in DEFAULT_LOCAL_SHELLS])
    stat_path.write_text(json.dumps(S_out, indent=1)); print(json.dumps({k: v for k, v in S_out.items() if k not in ('det',)}), flush=True)


if __name__ == '__main__':
    main()
