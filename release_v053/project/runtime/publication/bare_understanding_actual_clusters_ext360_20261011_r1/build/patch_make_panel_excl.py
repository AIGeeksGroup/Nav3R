"""fix2 (ADDENDUM_1_GT_ALIGNMENT_ZH.md): make_panel.py skips identities listed in the route's GT_ALIGNMENT_EXCLUSIONS.json."""
import hashlib, json, sys, time
from pathlib import Path
H = Path(sys.argv[1]); f = H / 'make_panel.py'; t = f.read_text(); before = hashlib.sha256(t.encode()).hexdigest()
def rep(old, new):
    global t
    assert t.count(old) == 1, (old, t.count(old)); t = t.replace(old, new)
rep("    info, sel, payload, idx = EXT.route_index(a.route)\n    panel = EXT.build_panel(idx)\n    missing = sorted(set(sel) - set(idx))\n",
    "    info, sel, payload, idx = EXT.route_index(a.route)\n    missing = sorted(set(sel) - set(idx))\n"
    "    # fix2 (route ADDENDUM_1_GT_ALIGNMENT_ZH.md): episodes whose semantic replay failed the unchanged depth-alignment gate are excluded\n"
    "    excl_p = Path(info['route']) / 'GT_ALIGNMENT_EXCLUSIONS.json'\n"
    "    excluded = sorted(e['identity_sha256'] for e in json.loads(excl_p.read_text())['excluded']) if excl_p.exists() else []\n"
    "    assert all(i in idx for i in excluded), 'excluded identity without a complete record'\n"
    "    idx = {k: v for k, v in idx.items() if k not in set(excluded)}\n"
    "    panel = EXT.build_panel(idx)\n")
rep("    meta = dict(schema='nav3r-und-ext360-panel-meta/v1', route=info, selection_episodes=len(sel), complete_episodes=len(idx), missing_identities=missing,",
    "    meta = dict(schema='nav3r-und-ext360-panel-meta/v1', route=info, selection_episodes=len(sel), complete_episodes=len(idx) + len(excluded), missing_identities=missing,\n"
    "                gt_alignment_excluded=excluded, gt_alignment_exclusions_sha256=(EXT.sha(excl_p) if excl_p.exists() else None),")
compile(t, 'make_panel.py', 'exec'); f.write_text(t)
man = H / 'build' / 'build_manifest_clusters_fix2.json'
assert not man.exists()
man.write_text(json.dumps(dict(file='make_panel.py', before_sha256=before, after_sha256=hashlib.sha256(t.encode()).hexdigest(), reason='ADDENDUM_1_GT_ALIGNMENT_ZH.md (route package): skip GT-alignment-excluded identities; recorded in panel meta', at=time.time()), indent=1))
print('patched', before[:12], '->', hashlib.sha256(t.encode()).hexdigest()[:12])
