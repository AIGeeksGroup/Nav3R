"""build-p1 TEST (GPU 5): the compact v2 prepared file is LOSSLESS for the model.
For a few decisions: M0 replay -> deployed prepare (full in-memory dict incl. source_indices / observation_count / age) vs the
compact npz written by s1_prepare_clouds_v2 (int16 grid, int8 batch, fp16 raw confidence, aux fields dropped):
  (a) train path (s1_finetune_pointsem_v1.forward_features, bf16 autocast) features bitwise equal;
  (b) deployed path (encode_frozen_backbone fp32 -> fp16 cache) features + locs bitwise equal;
  (c) informational: |bf16-train - fp32-deployed| feature difference after Morton realignment (exact coord match).
Usage: --prepared DIR --n 3 --out FILE
"""
import argparse, glob, json, os, sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import s1_finetune_pointsem_v1 as FT  # noqa: E402
import p1v2_common as C  # noqa: E402
sys.path.insert(0, str(C.CODE))   # nav3r from the DEPLOYED code root (FT puts recon_fix first; encoder file identical, ptv3_bridge differs)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--prepared', required=True); ap.add_argument('--n', type=int, default=3); ap.add_argument('--out', required=True); ap.add_argument('--backbone', default=''); ap.add_argument('--head', default='')
    a = ap.parse_args(); C.set_deployed_env()
    from nav3r.integration.sonata_bridge import prepare_sonata_from_sim3_aligned_navr1_package as prepare
    from nav3r.integration.ptv3_bridge import PTV3PreprocessConfig
    from nav3r.integration.ptv3_token_encoder import numpy_ptv3_to_torch
    from scipy.spatial import cKDTree
    cfg = PTV3PreprocessConfig(**C.DEPLOYED_PREP); device = torch.device('cuda'); enc = FT.build_encoder(device, str(C.SONATA))
    if a.backbone: enc.backbone.load_state_dict(torch.load(a.backbone, map_location='cpu', weights_only=False)['state'])
    enc.eval(); head = None
    if a.head:
        head = FT.PointHead().to(device); head.load_state_dict(torch.load(a.head, map_location='cpu', weights_only=False)['state']); head.eval()
    files_idx, recs = C.inflow_index()
    out = []; torch.cuda.reset_peak_memory_stats()
    for f in sorted(glob.glob(a.prepared + '/*.npz'))[:a.n]:
        ident, dec = os.path.basename(f)[:-4].rsplit('_', 1); dec = int(dec)
        st = {'M0': C.MapState(C.POLICIES['M0'])}
        for d in sorted(files_idx[ident]['inflow']):
            if d > dec: break
            z = np.load(files_idx[ident]['inflow'][d]); C.apply_inflow(st, z)
        assert st['M0'].sha() == str(z['map_sha256'])
        full = prepare(st['M0'].package(), sim3_reconstruction_to_habitat=np.eye(4, dtype=np.float32), reference_camera_c2w_opengl=z['reference_pose_c2w_opengl'], config=cfg, normal_neighbors=C.NORMAL_NEIGHBORS)
        full = {k: v for k, v in full.items() if k != 'metadata'}
        comp, y, _, _ = FT.load_prepared(f)
        r = dict(file=os.path.basename(f)[:20], n=int(len(comp['coord'])), arrays_equal_after_cast={k: bool(np.array_equal(np.asarray(full[k]).astype(np.float64), np.asarray(comp[k]).astype(np.float64))) for k in comp})
        with torch.no_grad():
            ft_full = FT.forward_features(enc, full); ft_comp = FT.forward_features(enc, comp)
            r['train_path_bitwise_equal'] = bool(torch.equal(ft_full, ft_comp))
            with torch.inference_mode():
                c_full = enc.encode_frozen_backbone(numpy_ptv3_to_torch(full, device=device)); c_comp = enc.encode_frozen_backbone(numpy_ptv3_to_torch(comp, device=device))
            r['deployed_path_bitwise_equal'] = bool(torch.equal(c_full['highres_backbone_features'], c_comp['highres_backbone_features']) and torch.equal(c_full['highres_point_locs'], c_comp['highres_point_locs']))
            r['deployed_dtype'] = str(c_full['highres_backbone_features'].dtype)
            locs = c_full['highres_point_locs'].float().cpu().numpy(); dm, perm = cKDTree(full['agent_coord']).query(locs, k=1)
            r['morton_realign_exact'] = bool(float(dm.max()) == 0.0 and len(np.unique(perm)) == len(perm))
            dep = c_full['highres_backbone_features'].float(); trn = ft_full[torch.as_tensor(perm, device=device)]
            r['bf16_train_vs_fp32_deployed'] = dict(max_abs=float((dep - trn).abs().max()), mean_abs=float((dep - trn).abs().mean()), feat_abs_mean=float(dep.abs().mean()),
                                                    cos_mean=float(torch.nn.functional.cosine_similarity(dep, trn, dim=1).mean()))
            # determinism of the deployed path (PTv3 sparse kernels)
            with torch.inference_mode():
                c_again = enc.encode_frozen_backbone(numpy_ptv3_to_torch(full, device=device))
            r['deployed_repeat_bitwise_equal'] = bool(torch.equal(c_full['highres_backbone_features'], c_again['highres_backbone_features']))
            r['deployed_repeat_max_abs'] = float((c_full['highres_backbone_features'].float() - c_again['highres_backbone_features'].float()).abs().max())
            ft_again = FT.forward_features(enc, full)
            r['train_path_repeat_max_abs'] = float((ft_full - ft_again).abs().max()); r['train_full_vs_compact_max_abs'] = float((ft_full - ft_comp).abs().max())
            ft32 = FT.forward_features(enc, full, use_amp=False)
            r['train_path_fp32_vs_deployed_max_abs'] = float((dep - ft32[torch.as_tensor(perm, device=device)]).abs().max())
            # model input tensors identical (the real losslessness criterion; aux keys of the full dict excluded)
            tf = numpy_ptv3_to_torch(full); tc = numpy_ptv3_to_torch(comp)
            r['model_input_tensors_equal'] = {k: bool(torch.equal(tf[k], tc[k])) for k in tc}
            if head is not None:
                gi = C.GOAL_CATS.index(str(np.load(f)['goal_category']).strip().lower())
                p_dep = torch.softmax(head(dep), -1); p_trn = torch.softmax(head(trn.float()), -1)
                r['head_bf16_vs_fp32'] = dict(argmax_agree=float((p_dep.argmax(-1) == p_trn.argmax(-1)).float().mean()), goal_p_max_abs=float((p_dep[:, gi] - p_trn[:, gi]).abs().max()),
                                              goal_p_mean_abs=float((p_dep[:, gi] - p_trn[:, gi]).abs().mean()), n_goal_gt05_dep=int((p_dep[:, gi] > 0.5).sum()), n_goal_gt05_trn=int((p_trn[:, gi] > 0.5).sum()))
        out.append(r); print(json.dumps(r), flush=True)
    res = dict(rows=out, peak_gib=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2))
    json.dump(res, open(a.out, 'w'), indent=1); print('peak GiB', res['peak_gib'])


if __name__ == '__main__':
    main()
