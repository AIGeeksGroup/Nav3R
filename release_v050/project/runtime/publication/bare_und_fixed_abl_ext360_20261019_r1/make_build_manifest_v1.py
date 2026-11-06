"""sha256 of every code / config file of the three 2026-10-19 understanding-ablation packages + the read-only sources they copy or
execute (provenance for the prereg addendum).  Run outputs (arms/, runs/, smoke_runs/, frames*/, logs/, build/*.json) are listed
by size only.  Usage: python3 make_build_manifest_v1.py OUT_JSON (inside this package, must not exist)."""
import hashlib
import json
import sys
import time
from pathlib import Path

H = Path(__file__).resolve().parent
PUB = H.parent
PKGS = ['bare_und_fixed_abl_ext360_20261019_r1', 'bare_und_route_ext360_every_20261019_r1', 'bare_und_ext360_rawframes_20261019_r1']
CODE_EXT = {'.py', '.json', '.txt', '.md', '.sh'}
OUTPUT_DIRS = {'arms', 'runs', 'smoke_runs', 'frames_r1', 'frames_every_r1', 'smoke_frames_r1', 'smoke_frames_every_r1', 'sample_frames_r1', 'logs', 'controller_logs', 'analysis_r1'}


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    out = Path(sys.argv[1]).resolve(); assert H in out.parents and not out.exists()
    res = dict(created=time.time(), packages={})
    for name in PKGS:
        d = PUB / name; files = {}; outputs = {}
        for p in sorted(d.rglob('*')):
            if not p.is_file():
                continue
            rel = p.relative_to(d); top = rel.parts[0]
            if top in OUTPUT_DIRS or (top == 'build' and p.suffix == '.json' and len(rel.parts) > 1 and rel.parts[1] != 'arms_every.json'):
                outputs[top] = outputs.get(top, 0) + p.stat().st_size; continue
            if p.suffix in CODE_EXT or top == 'build':
                files[str(rel)] = dict(sha256=sha(p), bytes=p.stat().st_size)
        res['packages'][name] = dict(files=files, output_bytes=outputs)
    sys.path.insert(0, str(H)); import abl_common as A  # noqa: E402
    res['read_only_sources'] = dict(A.PINS)
    out.write_text(json.dumps(res, indent=1)); print(json.dumps({k: len(v['files']) for k, v in res['packages'].items()}))


if __name__ == '__main__':
    main()
