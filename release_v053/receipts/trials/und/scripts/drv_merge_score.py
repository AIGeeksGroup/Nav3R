"""Driver (not pipeline code): merge + validate + score one hand-launched replay_actual.py run, using the package's own
functions and its unmodified score_actual.py, restricted to the given identities.  Runs inside sbx.sh.
usage: drv_merge_score.py BASE_DIR_NAME ID,ID OUT_JSON
  BASE_DIR_NAME: sub-directory of the actual-clusters package that holds shard00/ (restored tree)."""
import json, os, subprocess, sys, time
from pathlib import Path

sys.dont_write_bytecode = True
W = Path(os.environ['W']); PUB = W / 'runtime/publication'
H = PUB / 'bare_understanding_actual_clusters_ext360_20261011_r1'
sys.path.insert(0, str(H))
import ext_common as EXT  # noqa: E402

name, ids, outj = sys.argv[1], sys.argv[2].split(','), sys.argv[3]
base = H / name
panel = json.loads((H / 'panel.json').read_text())
t0 = time.time()
merge = EXT.merge_replay(base, 1)
val = EXT.validate_replay(base / 'merged', panel, ids, 'ext360')
sub = [p for p in panel if p['identity'] in set(ids)]
subp = base / 'sub_panel.json'; subp.write_text(json.dumps(sub, indent=1))
scenes = len({p['scene'] for p in sub})
log = base / 'scoring.log'
with log.open('x') as f:
    rc = subprocess.run([sys.executable, '-B', str(H / 'score_actual.py'), '--route', 'ext360', '--panel', str(subp), '--replay', str(base / 'merged'),
                         '--out', str(base / 'scores'), '--expect-scenes', str(scenes)], stdout=f, stderr=subprocess.STDOUT).returncode
Path(outj).write_text(json.dumps(dict(merge=merge, validation=val, states=len(sub), scenes=scenes, scoring_exit=rc, seconds=round(time.time() - t0, 1)), indent=1))
print('merge+validate+score exit', rc, 'states', len(sub), 'scenes', scenes, 'validation passed', val['passed'], 'point_selected_states', val['point_selected_states'], 'seconds', round(time.time() - t0, 1))
sys.exit(rc)
