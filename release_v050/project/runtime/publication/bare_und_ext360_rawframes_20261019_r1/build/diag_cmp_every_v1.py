"""Diagnostic: standalone re-render vs EVERY-capture frame (key-exact) for the attempt frames of one episode; stride-2 depth / rgb
differences.  Usage: CUDA_VISIBLE_DEVICES=g python diag_cmp_every_v1.py ID EVERY_FRAMES_DIR OUT_JSON"""
import json, sys
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
H = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(H)); sys.path.insert(0, str(H / 'build'))
import render_rawframes_v1 as RR  # noqa: E402
import diag_render_v1 as DR  # noqa: E402


def main():
    ident, edir, outp = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]).resolve(); assert H in outp.parents and not outp.exists()
    R = RR.load_runner(); sel = {e['identity_sha256']: e for e in json.loads((RR.CAPTURE / 'selection360.json').read_text())['episodes']}[ident]
    run_dir, rec = RR.capture_index({ident})[ident]
    j = json.loads((edir / f'{ident}.json').read_text()); z = np.load(edir / f'{ident}.npz')
    seqs = [a['seq'] for a in j['attempts']]
    man, fr = DR.frames(R, ident, sel, run_dir, rec, seqs)
    res = []
    for k, sq in enumerate(seqs):
        d, rgb, ok = fr[sq]; d2 = d[0::2, 0::2]; v2 = np.isfinite(d2) & (d2 >= 0.5) & (d2 <= 5.0)
        ds = np.where(v2, d2, 0.0).astype(np.float32); diff = np.abs(ds.astype(np.float64) - z['depth_s2'][k].astype(np.float64))
        rs = np.where(v2[..., None], rgb[0::2, 0::2], 0)
        res.append(dict(seq=sq, key_ok_standalone=bool(ok), depth_px_diff=int((diff > 0).sum()), depth_max_diff=float(diff.max()), valid_px_diff=int((v2 != (z['depth_s2'][k] > 0)).sum()),
                        rgb_px_diff=int((rs != z['rgb_s2'][k]).any(-1).sum())))
    bad = [r for r in res if not r['key_ok_standalone'] or r['depth_px_diff'] or r['rgb_px_diff']]
    outp.write_text(json.dumps(dict(identity=ident, attempts=len(res), differing=bad), indent=1)); print(json.dumps(bad, indent=1))


if __name__ == '__main__':
    main()
