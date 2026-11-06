"""REDO identity head v2 (2026-10-07), step 3c: preregistered median-seed choice for the s_q_mlp family.

Rule (identical to f3_summarize_v1.median_seed, which produced strict_median_runs.json): cand = sorted([(selection
pick_correct_new of the run's best checkpoint, run name)]); median = cand[len(cand) // 2] (ties broken by run name, as
the tuple sort does).  Before choosing, every run is validated: result.json args == the deployed recipe (inputs
qfeat+logit, hidden 256, lr 1e-3, wd 1e-3, epochs, seed == run name, strict positives / feature cache / pack == the
given files), train.log reports 'missing keys 0' (strict labels cover every row), best_head.pt exists.
Outputs: <out_prefix>.json in the v1 format ({"s_q_mlp": "<run>"}) and <out_prefix>_detail.json (all seeds, checkpoint
path + sha256, inputs).
Usage: python median_seed_v2.py <runs_dir> <out_prefix> [--epochs 40] [--seeds 42 123 777] [--strict F] [--ti DIR]
"""
import sys
sys.dont_write_bytecode = True
import argparse
import hashlib
import json
import time
from pathlib import Path

PKG = Path(__file__).resolve().parent


def sha256_file(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('runs'); ap.add_argument('out_prefix')
    ap.add_argument('--epochs', type=int, default=40); ap.add_argument('--seeds', type=int, nargs='+', default=[42, 123, 777])
    ap.add_argument('--strict', default=str(PKG / 'strict_labels/strict_positives.json')); ap.add_argument('--ti', default=str(PKG / 'trainer_inputs'))
    a = ap.parse_args(); runs = Path(a.runs)
    outj = Path(a.out_prefix + '.json'); outd = Path(a.out_prefix + '_detail.json')
    for p in (outj, outd):
        if p.exists():
            raise SystemExit(f'refusing to overwrite {p}')
    strict = str(Path(a.strict).resolve()); ti = Path(a.ti).resolve()
    rows = {}
    for s in a.seeds:
        name = f's_q_mlp_s{s}'; d = runs / name
        r = json.load(open(d / 'result.json')); g = r['args']
        exp = dict(inputs='qfeat+logit', hidden=256, lr=1e-3, wd=1e-3, epochs=a.epochs, seed=s, limit=0)
        bad = {k: (g.get(k), v) for k, v in exp.items() if g.get(k) != v}
        if str(Path(g['positives_json']).resolve()) != strict: bad['positives_json'] = (g['positives_json'], strict)
        if str(Path(g['feature_cache']).resolve()) != str(ti / 'frozen_features.pt'): bad['feature_cache'] = (g['feature_cache'], str(ti / 'frozen_features.pt'))
        if str(Path(g['packed']).resolve()) != str(ti / 'packed'): bad['packed'] = (g['packed'], str(ti / 'packed'))
        assert not bad, (name, bad)
        log = (d / 'train.log').read_text()
        assert 'missing keys 0 ' in log, f'{name}: strict labels do not cover every row'
        assert (d / 'best_head.pt').is_file(), name
        rows[name] = dict(seed=s, sel_pick=r['selection']['pick_correct_new'], sel_base=r['selection']['pick_correct_base'], sel_n=r['selection']['n'],
                          best_epoch=r['best_epoch'], conf_pick=r['confirmation']['pick_correct_new'], conf_base=r['confirmation']['pick_correct_base'],
                          conf_n=r['confirmation']['n'], conf_net=r['confirmation']['net_rescue'], conf_ci=r['confirmation']['net_rescue_ci95'],
                          checkpoint=str((d / 'best_head.pt').resolve()), checkpoint_sha256=sha256_file(d / 'best_head.pt'), g0=r.get('g0'))
    cand = sorted([(rows[n]['sel_pick'], n) for n in rows])
    med = cand[len(cand) // 2][1]
    json.dump({'s_q_mlp': med}, open(outj, 'w'))
    detail = dict(schema='nav3r-redo-median-seed/v2', created=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), family='s_q_mlp (fixed in advance)',
                  rule='sorted([(selection pick_correct_new, run name)])[len // 2] (= f3_summarize_v1.median_seed)', sorted_candidates=cand, median_run=med,
                  checkpoint=rows[med]['checkpoint'], checkpoint_sha256=rows[med]['checkpoint_sha256'], runs=rows,
                  strict_positives=strict, strict_positives_sha256=sha256_file(strict), feature_cache_sha256=sha256_file(ti / 'frozen_features.pt'),
                  script_sha256=sha256_file(Path(__file__).resolve()))
    json.dump(detail, open(outd, 'w'), indent=1)
    print(json.dumps({k: detail[k] for k in ('sorted_candidates', 'median_run', 'checkpoint', 'checkpoint_sha256')}, indent=1))


if __name__ == '__main__':
    main()
