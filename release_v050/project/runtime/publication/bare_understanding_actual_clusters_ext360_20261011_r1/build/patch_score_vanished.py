import hashlib, json, sys, time
from pathlib import Path
H = Path(sys.argv[1]); f = H / 'score_actual.py'; t = f.read_text(); before = hashlib.sha256(t.encode()).hexdigest()
def rep(old, new):
    global t
    assert t.count(old) == 1, (old, t.count(old)); t = t.replace(old, new)
rep("targets=p['visible_target_ids'];assert all((ids==t).any() for t in targets)",
    "targets=[t for t in p['visible_target_ids'] if (ids==t).any()];vanished=[t for t in p['visible_target_ids'] if t not in targets]  # ADDENDUM_2: unevaluable (no reference point after thinning)")
rep("rec=dict(identity=k[0],decision=k[1],scene=p['scene'],category=p['category'],step=p['step'],visible=bool(targets),",
    "rec=dict(identity=k[0],decision=k[1],scene=p['scene'],category=p['category'],step=p['step'],visible=bool(targets),vanished_visible_targets=vanished,")
compile(t, 'score_actual.py', 'exec'); f.write_text(t)
man = H / 'build' / 'build_manifest_clusters_fix3.json'; assert not man.exists()
man.write_text(json.dumps(dict(file='score_actual.py', before_sha256=before, after_sha256=hashlib.sha256(t.encode()).hexdigest(), reason='ADDENDUM_2_VANISHED_TARGET_ZH.md', at=time.time()), indent=1))
print('patched', before[:12], '->', hashlib.sha256(t.encode()).hexdigest()[:12])
