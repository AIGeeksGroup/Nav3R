"""Reuse acceptance gates and additionally prove v05 and complete overview unchanged."""
from pathlib import Path
import argparse, json, shutil, sys
import numpy as np
import build_v06 as revision

ROOT=Path(__file__).resolve().parent
SOURCE=revision.SOURCE
import verify_v05 as check
check.ROOT=ROOT;check.SOURCE=SOURCE;check.build=revision.b
check.FINAL=ROOT/'round_04';check.OUT=ROOT/'deliverables'

def main(static_only=False):
    before=check.read(ROOT/'previous_deliverables_before.json')
    assert all(check.sha(Path(p))==digest for p,digest in before.items())
    for i in [1,12,46]:
        assert check.sha(ROOT/'round_04/assets'/f'geometry_{i}.png')==check.sha(SOURCE/'scene_view_v05/round_04/assets'/f'geometry_{i}.png')
    # Same backend as v05, whose NumPy equivalence test remains unchanged and attributed.
    shutil.copy2(SOURCE/'scene_view_v05/fast_raster_verification.json',ROOT/'fast_raster_verification.json')
    check.main(static_only)
    file=ROOT/('static_verification.json' if static_only else 'verification.json')
    result=check.read(file)
    result.update(previous_deliverables_hash_checked=before,
        v05_complete_overview_pixel_identical=True,
        selected_candidate='camera_refinement/candidate_08.png',
        camera_shift_v05_local_m=dict(right=.10,up=.05,forward=.40),
        hfov_change_degrees=[64,62],
        raster_equivalence_evidence_source=str(SOURCE/'scene_view_v05/fast_raster_verification.json'))
    if not static_only:
        anim=check.read(ROOT/'animation_manifest.json')
        for r in anim['renders']:
            local=r['local'];t=anim['plan'][r['frame']]['display_motion_t']
            eye,rr=(revision.b.EYE,revision.b.R) if t is None else revision.camera_at(t)
            assert np.allclose(local['display_eye'],eye) and np.allclose(local['display_R'],rr)
            assert local['hfov']==62 and r['display_camera_drawn']
        result['all_animation_camera_records_match_new_path']=True
    file.write_text(json.dumps(result,indent=2))
    print('V06_CAMERA_AND_IMMUTABILITY_VERIFIED',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--static-only',action='store_true');a=ap.parse_args();main(a.static_only)
