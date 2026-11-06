"""Thin driver, no pipeline code edited: registers one extra route name in ext_common.ROUTES that points at today's capture, then runs the
package's own build_panel / replay_actual.main / merge_replay / validate_replay / score_actual.main on that capture.
usage: step9_chain.py panel|replay|post TAG ID"""
import json, os, sys
from pathlib import Path

sys.dont_write_bytecode = True
W = Path(os.environ['W']); H = W / 'runtime/publication/bare_understanding_actual_clusters_ext360_20261011_r1'
sys.path.insert(0, str(H))
import ext_common as EXT  # noqa: E402

mode, tag, ident = sys.argv[1:4]
EXT.ROUTES['trialcap'] = dict(route=EXT.NEW_ROUTE, selection='selection360.json', runs=f'smoke_runs/{tag}', manifest=True)
base = H / f'trialund_chain_{tag}'
if mode == 'panel':
    base.mkdir()
    info, sel, payload, idx = EXT.route_index('trialcap')
    assert set(idx) == {ident}, sorted(idx)
    panel = EXT.build_panel(idx)
    (base / 'panel.json').write_text(json.dumps(panel, indent=1))
    print('panel states', len(panel), [p['decision'] for p in panel], 'gt', panel[0]['gt_path'])
elif mode == 'replay':
    import replay_actual
    sys.argv = ['replay_actual.py', '--route', 'trialcap', '--panel', str(base / 'panel.json'), '--components', str(W / 'runtime/publication/bare_redo_und_readout_20261007_r1/components.json'),
                '--out', str(base / 'shard00'), '--episodes', ident, '--shard', '0', '--nshards', '1']
    replay_actual.main()
elif mode == 'post':
    panel = json.loads((base / 'panel.json').read_text())
    merge = EXT.merge_replay(base, 1)
    val = EXT.validate_replay(base / 'merged', panel, [ident], 'trialcap')
    print(json.dumps({k: v for k, v in val.items() if k != 'route'}))
    import score_actual
    sys.argv = ['score_actual.py', '--route', 'trialcap', '--panel', str(base / 'panel.json'), '--replay', str(base / 'merged'), '--out', str(base / 'scores'), '--expect-scenes', '1']
    score_actual.main()
