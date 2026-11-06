"""Run inside the sandbox.  Non-launching check of everything the frozen controllers verify before launching, on the RESTORED tree.
Does not change anything.  Prints every missing / mismatching file with its size in the original tree (via $HOME/_orig)."""
import hashlib, importlib.util, json, os, sys
from pathlib import Path
HOME = Path(os.environ['HOME']); W = HOME / 'workspace/physbench_nav3r_objectnav_20260814'; ORIG = HOME / '_orig'
PUB = W / 'runtime/publication'
P = PUB / 'bare_active_osg_conf360_20261012_r1'; A = PUB / 'bare_active_und_abl_conf360_20261019_r1'
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()
bad = []; ok = 0
def check(p, want, why):
    global ok
    p = Path(p)
    if not p.exists():
        rel = p.relative_to(W) if str(p).startswith(str(W)) else p
        o = ORIG / rel
        bad.append(dict(path=str(rel), why=why, missing=True, in_orig=o.exists(), orig_size=(o.stat().st_size if o.exists() else None))); return
    if want is not None and sha(p) != want:
        bad.append(dict(path=str(p), why=why, missing=False, sha_mismatch=True)); return
    ok += 1
f = json.loads((P / 'freeze.json').read_text())
check(f['protocol_file'], f['protocol_sha256'], 'conf360.protocol')
for p, h in f['source_sha256'].items(): check(p, h, 'conf360.source_sha256')
for p, h in f['local_code_sha256'].items(): check(P / p, h, 'conf360.local_code_sha256')
for p, h in f['local_config_sha256'].items(): check(P / p, h, 'conf360.local_config_sha256')
print('conf360 freeze checks ok', ok, 'bad', len(bad))
cfgs = [PUB / 'bare_redo_closedloop_e1p1_20261008_r1/package_config.json', PUB / 'bare_redo_closedloop_20261007_r1/package_config.json', P / 'e1p1/package_config.json', P / 'E1/package_config.json', A / 'abl_raw/package_config.json']
for c in cfgs:
    check(c, None, 'package_config')
    if not c.exists(): continue
    d = json.loads(c.read_text())
    for n, v in d.get('code_sha256', {}).items():
        if '/' in n: check(Path(d['code_root']) / n, v, 'code_sha256:' + c.parent.name)
    pv = d['provenance']
    for k, v in pv.items():
        if k.endswith('_sha256') and isinstance(pv.get(k[:-7]), str) and pv[k[:-7]].startswith('/'): check(pv[k[:-7]], v, 'provenance:' + k)
    if 'file' in pv: check(pv['file'], pv.get('file_sha256'), 'provenance.file')
    for arm, s in d['arms'].items():
        for key, h in (s.get('component_sha256') or {}).items():
            val = s
            for part in key.split(':'):
                val = val.get(part) if isinstance(val, dict) else None
            if isinstance(val, str) and val.startswith('/'): check(val, h, 'component:%s:%s' % (c.parent.name, key))
    print(c.parent.name, 'keys', sorted(d.keys()))
print('after package configs ok', ok, 'bad', len(bad))
sys.path.insert(0, str(A)); sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location('sru', A / 'setup_and_run_und_abl.py'); m = importlib.util.module_from_spec(spec); sys.modules['sru'] = m; spec.loader.exec_module(m)
for p, h in m.PINS.items(): check(p, h, 'und_abl.PINS')
fz = json.loads((A / 'freeze.json').read_text())
print('und_abl freeze keys', sorted(fz.keys()))
for key in ('local_code_sha256', 'local_analysis_sha256_at_setup'):
    for p, h in (fz.get(key) or {}).items(): check(A / p, h, 'und_abl.' + key)
for p, h in (fz.get('source_sha256') or {}).items(): check(p, h, 'und_abl.source_sha256')
print('total ok', ok, 'bad', len(bad))
print(json.dumps(bad, indent=0))
