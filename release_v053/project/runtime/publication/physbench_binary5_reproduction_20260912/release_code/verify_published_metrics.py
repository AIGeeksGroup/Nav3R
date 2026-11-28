"""Recompute all 33 paired results from downloaded evidence, without a GPU."""
import argparse
import importlib.util
import json
from pathlib import Path
import tempfile

HERE = Path(__file__).resolve().parent

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--evidence', required=True, type=Path)
    a = p.parse_args()
    root = a.evidence.resolve()
    spec = importlib.util.spec_from_file_location('comparison', HERE / 'runner/compare_reproduction.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    old = json.loads((root / 'historical_metrics.json').read_text())
    new = json.loads((root / 'hm3d_eval_r1/HM3D/metrics.json').read_text())
    rows = mod.pairs(old['scenes'], new['scenes'], 'HM3D')
    for name in ['7scenes', 'NRGBD']:
        x = json.loads((root / f'historical_external_{name}_metrics.json').read_text())
        y = json.loads((root / f'external_eval_r1/{name}/metrics.json').read_text())
        rows += mod.pairs(x['per_scene'], y['per_scene'], name)
    expected = json.loads((root / 'reproduction_comparison.json').read_text())
    assert rows == expected['pairs'] and len(rows) == 33
    for name, datasets in [('HM3D', ['HM3D']), ('7scenes', ['7scenes']), ('NRGBD', ['NRGBD']), ('External27', ['7scenes', 'NRGBD'])]:
        sub = [r for r in rows if r['dataset'] in datasets]
        assert mod.aggregate(sub) == expected['groups'][name]['metrics']
        assert len(sub) == expected['groups'][name]['sequence_count']
    print(json.dumps({'passed': True, 'paired_sequences': len(rows), 'all_eight_metrics_four_aggregates_exact': True}))

if __name__ == '__main__':
    main()
