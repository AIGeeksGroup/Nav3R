"""Stage the pack: real copies of the 480 files the evaluators open, zero-byte stand-ins for frames they only count, and a short note."""
import json
import os
import shutil
import sys

T = '/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/trial/table2/full'
stage = sys.argv[1]
sel = [l.strip() for l in open(T + '/selected.txt') if l.strip()]
lst = [l.strip() for l in open(T + '/listing_only.txt') if l.strip()]
assert not set(sel) & set(lst)
for f in sel:
    d = os.path.join(stage, f)
    os.makedirs(os.path.dirname(d), exist_ok=True)
    shutil.copyfile(os.path.join(T, 'inputs', f), d)
for f in lst:
    d = os.path.join(stage, f)
    os.makedirs(os.path.dirname(d), exist_ok=True)
    open(d, 'xb').close()
note = f"""Nav3R Table II evaluation inputs: 6 HM3D test scenes, 18 7-Scenes sequences, 9 Neural RGB-D sequences.
Cut from data.tar.gz (sha256 defd8a3b1f28c0eaee0d37412629a320d49be98cb61d64065e6252fb154874b6).
Contains HM3D-derived frames. Keep it private.

{len(sel)} files are real. {len(lst)} files are ZERO-BYTE PLACEHOLDERS, not damage: the external evaluators count frames by listing
frame-*.color.png and images/ but open only the selected frames. Opening a placeholder fails with an error, so it cannot change a result silently.
Do not use this pack for anything except those 33 evaluation sequences.

Use, with PARENT being the folder holding data/:
  --data_root PARENT/data/processed_hm3d
  --root_7scenes PARENT/data/7scenes --root_nrgbd PARENT/data/neural_rgbd, with PARENT as the working directory of the external evaluator
Check: cd PARENT && sha256sum -c table2_inputs.files.sha256
"""
open(os.path.join(stage, 'README_PACK.txt'), 'w').write(note)
print('staged real', len(sel), 'placeholders', len(lst), 'real bytes', sum(os.path.getsize(os.path.join(stage, f)) for f in sel))
