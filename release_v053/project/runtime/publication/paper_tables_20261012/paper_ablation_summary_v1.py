"""Final ablation summary (PREREG_PAPER_ABLATIONS_ZH.md section 3).  Read-only on records.
Primary family (7): Nav3R - X on std SR@0.10 for X in {RAW, WS(mean of donors 1-3 per episode), COORD, NOGATE, PTV3Z, FSHUF, EVERY};
scene-cluster bootstrap (10000) + scene sign-flip (200000); Holm over the 7 sign-flip p-values.
Also every arm's full metric table and X - E1.  Usage: paper_ablation_summary_v1.py OUT_JSON OUT_MD"""
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_nav_tables_v1 as T  # noqa: E402

PUB = '/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication'
A = PUB + '/bare_paper_ablations_20261012_r2'
SEL = A + '/selection1000.json'
SRC = {
    'E1': [PUB + '/bare_redo_closedloop_20261007_r1/runs/E1_chunk*/rollout/records_*.jsonl', PUB + '/bare_redo_closedloop_c1000_E1_20261011_r1/runs/E1_chunk*/rollout/records_*.jsonl'],
    'NAV3R': [PUB + '/bare_redo_closedloop_e1p1_20261008_r1/runs/e1p1_chunk*/rollout/records_*.jsonl', PUB + '/bare_redo_closedloop_c1000_e1p1_20261011_r1/runs/e1p1_chunk*/rollout/records_*.jsonl'],
}
for k, arm in (('RAW', 'abl_raw'), ('WS1', 'abl_ws1'), ('WS2', 'abl_ws2'), ('WS3', 'abl_ws3'), ('COORD', 'abl_coord'), ('NOGATE', 'abl_nogate'),
               ('PTV3Z', 'abl_ptv3zero'), ('FSHUF', 'abl_fshuf'), ('EVERY', 'abl_everyobs')):
    SRC[k] = [A + f'/runs/{arm}_chunk*/rollout/records_*.jsonl']
PRIMARY = ['RAW', 'WS', 'COORD', 'NOGATE', 'PTV3Z', 'FSHUF', 'EVERY']


def holm(ps):
    order = sorted(range(len(ps)), key=lambda k: ps[k]); m = len(ps); adj = [0.0] * m; run = 0.0
    for r, k in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[k])); adj[k] = run
    return adj


def main():
    out_json, out_md = Path(sys.argv[1]), Path(sys.argv[2]); assert not out_json.exists() and not out_md.exists()
    sel = {e['identity_sha256'] for e in json.loads(Path(SEL).read_text())['episodes']}
    arms = {k: {i: v for i, v in T.load(g).items() if i in sel} for k, g in SRC.items()}
    for k, v in arms.items():
        assert len(v) == 1000, (k, len(v))
    ids = sorted(sel); assert all(set(arms[k]) == set(ids) for k in arms)
    # WS = per-episode mean over the three donors
    arms['WS'] = {i: dict(arms['WS1'][i], **{m: float(np.mean([arms[d][i][m] for d in ('WS1', 'WS2', 'WS3')])) for m in T.METRICS}) for i in ids}
    sc = [arms['E1'][i]['scene'] for i in ids]
    res = dict(n=len(ids), arms={}, primary={}, vs_e1={})
    for k, x in arms.items():
        res['arms'][k] = {m: float(np.mean([x[i][m] for i in ids])) for m in T.METRICS}
    for k in PRIMARY:
        res['primary'][k] = {m: dict(diff_boot=T.boot(sc, [arms['NAV3R'][i][m] - arms[k][i][m] for i in ids]),
                                     signflip_p=T.flip(sc, [arms['NAV3R'][i][m] - arms[k][i][m] for i in ids])) for m in ('sr010', 'spl010', 'sr025', 'spl025', 'softspl', 'dtg')}
    for k in list(SRC) + ['WS']:
        if k == 'E1': continue
        res['vs_e1'][k] = dict(diff_boot=T.boot(sc, [arms[k][i]['sr010'] - arms['E1'][i]['sr010'] for i in ids]),
                               signflip_p=T.flip(sc, [arms[k][i]['sr010'] - arms['E1'][i]['sr010'] for i in ids]))
    ps = [res['primary'][k]['sr010']['signflip_p'] for k in PRIMARY]
    res['holm'] = dict(order=PRIMARY, raw_p=ps, holm_p=holm(ps))
    out_json.write_text(json.dumps(res, indent=1))
    L = ['| Arm | SR@0.10 | SPL@0.10 | SR@0.25 | SoftSPL | DTG | Nav3R − arm, SR@0.10 [95% CI] | p (Holm) | arm − MTU3D, SR@0.10 [95% CI] |', '|---|---|---|---|---|---|---|---|---|']
    for k in ['E1', 'NAV3R', 'RAW', 'WS', 'WS1', 'WS2', 'WS3', 'COORD', 'NOGATE', 'PTV3Z', 'FSHUF', 'EVERY']:
        a = res['arms'][k]; row = f"| {k} | {100*a['sr010']:.1f} | {100*a['spl010']:.2f} | {100*a['sr025']:.1f} | {100*a['softspl']:.2f} | {a['dtg']:.3f} | "
        if k in res['primary']:
            b = res['primary'][k]['sr010']['diff_boot']; hp = res['holm']['holm_p'][PRIMARY.index(k)]
            row += f"{100*b[0]:+.2f} [{100*b[1]:+.2f}, {100*b[2]:+.2f}] | {hp:.4f} | "
        else:
            row += '– | – | '
        if k in res['vs_e1']:
            b = res['vs_e1'][k]['diff_boot']; row += f"{100*b[0]:+.2f} [{100*b[1]:+.2f}, {100*b[2]:+.2f}] |"
        else:
            row += '– |'
        L.append(row)
    out_md.write_text('\n'.join(L) + '\n'); print('\n'.join(L))


if __name__ == '__main__':
    main()
