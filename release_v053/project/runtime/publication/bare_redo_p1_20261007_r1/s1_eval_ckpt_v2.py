"""build-p1 S1 confirmation gate (replaces the val-36 launch gate, audit m5): point-wise goal mIoU of a (backbone, pointsem
head) pair on ONE train S2 partition of the v2 prepared clouds.  Two precisions:
  * train  : evaluate() of the UNCHANGED s1_finetune_pointsem_v1.py (bf16 autocast forward, input order) - the metric the
             fine-tune selects on;
  * deployed: the worker path (encode_frozen_backbone fp32, fp16 high-res cache in Morton order, head(feats.float())); labels
             realigned to the Morton order by EXACT coordinate match (agent_coord == highres_point_locs, asserted dmax == 0).
Candidates (prereg draft): new S1, old S1 (bare_s1_pointsem_finetune_20260921_r1/runs/s1_ft_e2), R2-init (frozen Sonata +
R2 v2 head = step 0 of the fine-tune).
Usage: --prepared DIR --ident-index DIR --partition confirmation --backbone PT|'' --head PT --out FILE [--precision both] [--limit N]
"""
import argparse, glob, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import s1_finetune_pointsem_v1 as FT  # noqa: E402  (byte-identical copy, sha-checked below)
import p1v2_common as C  # noqa: E402
sys.path.insert(0, str(C.CODE))   # nav3r from the DEPLOYED code root (FT puts recon_fix first; encoder file identical, ptv3_bridge differs)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--prepared', required=True); ap.add_argument('--ident-index', required=True); ap.add_argument('--partition', default='confirmation')
    ap.add_argument('--backbone', default=''); ap.add_argument('--head', required=True); ap.add_argument('--out', required=True); ap.add_argument('--precision', default='both', choices=['train', 'deployed', 'both']); ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    assert C.sha256_file(Path(__file__).resolve().parent / 's1_finetune_pointsem_v1.py') == C.sha256_file(C.P / 'bare_s1_pointsem_finetune_20260921_r1/s1_finetune_pointsem_v1.py')
    from nav3r.integration.ptv3_token_encoder import numpy_ptv3_to_torch
    from scipy.spatial import cKDTree
    part = C.partition_map(); ident_scene = {}
    for f in glob.glob(a.ident_index + '/index_*.jsonl'):
        for l in open(f):
            r = json.loads(l); ident_scene[r['identity']] = r['scene']
    files = sorted(f for f in glob.glob(a.prepared + '/*.npz') if part.get(ident_scene.get(os.path.basename(f)[:-4].rsplit('_', 1)[0])) == a.partition)
    if a.limit: files = files[:a.limit]
    device = torch.device('cuda'); enc = FT.build_encoder(device, str(C.SONATA))
    if a.backbone: enc.backbone.load_state_dict(torch.load(a.backbone, map_location='cpu', weights_only=False)['state'])
    enc.eval(); head = FT.PointHead().to(device); head.load_state_dict(torch.load(a.head, map_location='cpu', weights_only=False)['state']); head.eval()
    res = dict(args=vars(a), n_clouds=len(files)); t0 = time.time()
    if a.precision in ('train', 'both'):
        res['train_precision'] = FT.evaluate(enc, head, files)
    if a.precision in ('deployed', 'both'):
        conf = np.zeros((FT.NC, FT.NC), np.int64)
        with torch.no_grad():
            for f in files:
                d, y, _, _ = FT.load_prepared(f)
                with torch.inference_mode():
                    cache = enc.encode_frozen_backbone(numpy_ptv3_to_torch(d, device=device))
                feats = cache['highres_backbone_features']; locs = cache['highres_point_locs'].float().cpu().numpy()
                dm, perm = cKDTree(d['agent_coord'].astype(np.float32)).query(locs, k=1)
                assert float(dm.max()) == 0.0 and len(np.unique(perm)) == len(perm), f'Morton realignment not exact {f}'
                pred = torch.cat([head(feats[i:i + 131072].float()).argmax(-1) for i in range(0, len(feats), 131072)]).cpu().numpy(); yy = y[perm]; m = yy >= 0
                np.add.at(conf, (yy[m], pred[m]), 1)
        res['deployed_precision'] = FT.metrics(conf)
    res['seconds'] = round(time.time() - t0, 1)
    json.dump(res, open(a.out, 'w'), indent=1, default=float)
    print(json.dumps({k: (v['goal_mIoU'] if isinstance(v, dict) and 'goal_mIoU' in v else v) for k, v in res.items() if k != 'args'}))


if __name__ == '__main__':
    main()
