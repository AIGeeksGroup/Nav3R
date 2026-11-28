"""RAW arm frames from the EVERY re-capture (2026-10-19; second, independent source for bare_und_ext360_rawframes_20261019_r1).

The every_observation re-capture (bare_und_route_ext360_every_20261019_r1) re-runs the unchanged capture pipeline on the same
route; its observed_frames/<identity>/<key>.npz are the habitat frames of the run, and validate_every_v1 asserts that the
re-capture's manifest keys equal the original manifest seq by seq.  Before the re-capture deletes its transient frames, this
extractor takes the frames of the ORIGINAL run's ZPlusM commit attempts (attempt list from the ORIGINAL record, deployed schedule
defer_commit_until_translation, exactly render_rawframes_v1.classify) and re-verifies each one: sha256(pose + depth) of the stored
arrays == the original manifest key.  Same cross-checks (inflow committed poses, rolled-back poses, RGB colour membership) and the
same compact output format as render_rawframes_v1 (frames_every_r1/<identity>.npz / .json, source 'every_capture').
Use: called by the EVERY post step (run_every_capture_v1.py, after validation, before cleanup) or
     python extract_every_frames_v1.py --every-run RUN --ids ID[,ID] [--out DIR]"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
H = Path(__file__).resolve().parent
sys.path.insert(0, str(H))
import render_rawframes_v1 as RR  # noqa: E402

OUT = H / 'frames_every_r1'


def extract_episode(every_run, ident, out=OUT):
    import cv2
    t0 = time.time(); out = Path(out); out.mkdir(exist_ok=True)
    jp = out / f'{ident}.json'
    if jp.exists():
        return json.loads(jp.read_text())
    run_dir, rec = RR.capture_index({ident})[ident]
    man = RR.jsonl(Path(run_dir) / 'observed_frames_manifest' / f'{ident}.jsonl')
    man_e = RR.jsonl(Path(every_run) / 'observed_frames_manifest' / f'{ident}.jsonl')
    assert [m['key'] for m in man] == [m['key'] for m in man_e], 'every re-capture frames differ from the original manifest'
    attempts, cats = RR.classify(rec)
    last_step = int(rec['decision_trace'][-1]['step']); n_after = sum(a['step'] > last_step for a in attempts)
    attempts = [a for a in attempts if a['step'] <= last_step]
    byreq = {}
    for m in man:
        byreq.setdefault(int(m['request_index']), []).append(m)
    for a in attempts:
        rows = [m for m in byreq.get(a['step'], []) if m['request_type'] == 'scan_update']
        assert rows, ('commit attempt without a new manifest frame', a['step'])
        a['seq'] = int(rows[-1]['seq']); a['key'] = rows[-1]['key']
    shp = tuple(man[0]['depth_shape']); n = len(attempts); h2, w2 = (shp[0] + 1) // 2, (shp[1] + 1) // 2
    depth_s2 = np.zeros((n, h2, w2), np.float32); rgb_s2 = np.zeros((n, h2, w2, 3), np.uint8); poses = np.zeros((n, 4, 4), np.float32); full_rgb = {}
    key_ok = 0
    for k, a in enumerate(attempts):
        f = Path(every_run) / 'observed_frames' / ident / f"{a['key']}.npz"
        with np.load(f) as z:
            rgb, depth, pose = np.asarray(z['rgb'], np.uint8), np.asarray(z['depth'], np.float32), np.asarray(z['sensor_pose_c2w'], np.float32)
        assert depth.shape == shp and rgb.shape == shp + (3,)
        ok = RR.frame_key(pose, depth) == a['key']; key_ok += int(ok)
        d2 = depth[0::2, 0::2]; r2 = rgb[0::2, 0::2]; v2 = np.isfinite(d2) & (d2 >= 0.5) & (d2 <= 5.0)
        depth_s2[k] = np.where(v2, d2, np.float32(0.0)); rgb_s2[k] = np.where(v2[..., None], r2, np.uint8(0)); poses[k] = pose; full_rgb[k] = rgb
    ipose, icol, rbp = RR.inflow_data(run_dir, ident, int(rec['decision_count']))
    acc = [k for k, a in enumerate(attempts) if a['zplusm'] == 'accepted']; rej = [k for k, a in enumerate(attempts) if a['zplusm'] == 'rejected']
    cx = dict(accepted_attempts=len(acc), inflow_merges=len(ipose), rejected_attempts=len(rej), rolled_back_merges=len(rbp))
    cx['accepted_poses_equal_inflow'] = bool(len(acc) == len(ipose) and all(np.array_equal(poses[k], p) for k, p in zip(acc, ipose)))
    it = iter(poses[k] for k in rej); cx['rolled_back_poses_in_rejected'] = bool(all(any(np.array_equal(p, q) for q in it) for p in rbp))
    fr = []
    for k, col in zip(acc, icol):
        wh = attempts[k]['model_input_wh']; best = 0.0
        for size in ((int(wh[0]), int(wh[1])), (int(wh[1]), int(wh[0]))):
            ref = set(RR.packed(cv2.resize(full_rgb[k], size, interpolation=cv2.INTER_AREA)).tolist())
            best = max(best, float(np.isin(RR.packed(col), np.fromiter(ref, np.uint32, len(ref))).mean()) if len(col) else 1.0)
        fr.append(best)
    cx['rgb_colour_membership_min'] = float(min(fr)) if fr else None; cx['rgb_colour_membership_mean'] = float(np.mean(fr)) if fr else None
    validated = bool(key_ok == n and cx['accepted_poses_equal_inflow'] and cx['rolled_back_poses_in_rejected'] and (cx['rgb_colour_membership_min'] in (None, 1.0)))
    res = dict(schema=RR.SCHEMA, source='every_capture', every_run=str(every_run), identity=ident, run_dir=str(run_dir), validated=validated, frame_shape=list(shp),
               stats=dict(frames=len(man), attempt_frames=n, attempt_key_equal=key_ok, key_equal=len(man) if key_ok == n else None, pose_equal=None,
                          note='all manifest keys equal the original (validate_every_v1); attempt frames re-hashed from the stored arrays'),
               runtime_categories=cats, cross_checks=cx, attempts=attempts, attempts_after_last_decision_dropped=n_after, last_decision_step=last_step,
               frames_sha256=None, frames_bytes=0, extractor_sha256=RR.sha(__file__), seconds=None)
    if validated:
        fp = out / f'{ident}.npz'; assert not fp.exists()
        np.savez_compressed(fp, depth_s2=depth_s2, rgb_s2=rgb_s2, poses=poses, steps=np.asarray([a['step'] for a in attempts], np.int64))
        res.update(frames_sha256=RR.sha(fp), frames_bytes=fp.stat().st_size)
    res['seconds'] = round(time.time() - t0, 1)
    jp.write_text(json.dumps(res, indent=1, allow_nan=False))
    return res


def extract_run(every_run, ids, out=OUT, skip_if_validated_in=None):
    """best effort for the EVERY post step: never raises; returns a summary (failures recorded in <out>/<id>.error.txt).
    skip_if_validated_in: a standalone-render frames dir; identities already validated there are not extracted (storage)."""
    s = dict(ok=0, failed=[], skipped=[])
    for ident in ids:
        if skip_if_validated_in is not None:
            jp = Path(skip_if_validated_in) / f'{ident}.json'
            if jp.exists() and json.loads(jp.read_text()).get('validated') is True:
                s['skipped'].append(ident); continue
        try:
            r = extract_episode(every_run, ident, out); s['ok'] += int(r['validated'])
            if not r['validated']:
                s['failed'].append(ident)
        except Exception:  # noqa: BLE001
            s['failed'].append(ident); (Path(out) / f'{ident}.error.txt').write_text(traceback.format_exc())
    return s


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--every-run', required=True); ap.add_argument('--ids', required=True); ap.add_argument('--out', default=str(OUT)); a = ap.parse_args()
    out = Path(a.out).resolve(); assert H in out.parents
    print(json.dumps(extract_run(a.every_run, a.ids.split(','), out), indent=1))
