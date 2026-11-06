"""CPU test of und_readout_common_v1_1 run resolution on the real route runs (read-only).  Usage: test_resolve_v1_1.py <out json>"""
import json, sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import und_readout_common_v1_1 as U  # noqa: E402

RUNS = U.ROUTE / 'runs'
rep = {}
sel, _ = U.load_selection()


def res(name, d):
    try:
        r = U.resolve_run(d); rep[name] = dict(ok=True, source=r['source'], file=Path(r['file']).name, label=r['label_subdir'], gt=r['gt_subdir'], schema=r['label_schema'],
                                                labeler=r['labeler_sha256'][:12], exporter=r['gt_exporter_sha256'][:12])
    except Exception as e:  # noqa: BLE001
        rep[name] = dict(ok=False, error=f'{type(e).__name__}: {str(e)[:200]}')


res('chunk0020_repaired', RUNS / 'und_route_chunk0020_g7')
res('chunk0024_v1_1', RUNS / 'und_route_chunk0024_g7')
res('smoke_v1_1', U.ROUTE / 'smoke_runs/smoke64_v1_1_g4_1791369113')
res('chunk0016_unvalidated', RUNS / 'und_route_chunk0016_g6')
res('chunk0004_no_completion', RUNS / 'und_route_chunk0004_g6')
res('smoke_v1_old_v3_schema', U.ROUTE / 'smoke_runs/smoke64_g6_lead1')
idx = U.route_index([RUNS / 'und_route_chunk0020_g7', RUNS / 'und_route_chunk0024_g7'], sel)
rep['route_index_two_runs'] = dict(episodes=len(idx), label_dirs=sorted({Path(e['label_dir']).name + '@' + Path(e['run_dir']).name for e in idx.values()}),
                                   slot_states=sum(len(U.slot_decisions(e)) for e in idx.values()), completion_recorded=all('completion' in e for e in idx.values()),
                                   resolution={Path(k).name: Path(v['file']).name for k, v in U.RESOLUTION.items()})
try:
    U.route_index([RUNS / 'und_route_chunk0020_g7', RUNS / 'und_route_chunk0016_g6'], sel); rep['mixed_with_unvalidated_fails'] = False
except U.RunResolutionError as e:
    rep['mixed_with_unvalidated_fails'] = 'und_route_chunk0016_g6' in str(e)
rep['all_ok'] = bool(rep['chunk0020_repaired']['ok'] and rep['chunk0020_repaired']['label'] == 'semantic_evaluation_v3_2' and rep['chunk0020_repaired']['source'] == 'completion_post_v1_2'
                     and rep['chunk0024_v1_1']['ok'] and rep['chunk0024_v1_1']['label'] == 'semantic_evaluation_v3_1' and rep['chunk0024_v1_1']['source'] == 'completion'
                     and rep['smoke_v1_1']['ok'] and not rep['chunk0016_unvalidated']['ok'] and not rep['chunk0004_no_completion']['ok']
                     and not rep['smoke_v1_old_v3_schema']['ok'] and rep['route_index_two_runs']['episodes'] == 8 and rep['route_index_two_runs']['completion_recorded']
                     and rep['mixed_with_unvalidated_fails'])
Path(sys.argv[1]).write_text(json.dumps(rep, indent=1))
print(json.dumps(rep, indent=1))
sys.exit(0 if rep['all_ok'] else 1)
