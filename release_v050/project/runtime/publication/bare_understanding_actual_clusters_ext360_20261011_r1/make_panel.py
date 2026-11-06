"""EXT360 panel builder (2026-10-11; prereg s.3: states = every label-slot state of every episode, as the original panel).

Builds the panel of one route (ext360 | smoke_old | orig180) directly from the route (ext_common.build_panel: label v3 rows,
GT v2 index + clouds, same-state pair rows; fields identical to bare_understanding_iou_e1p1_20261009_r1/prepare_panel.py) and
writes <out> (panel, refuses to overwrite) + <out stem>_meta.json (counts, missing identities, run resolution).
--compare-original PANEL: compare the built panel field by field (and in order) with a frozen panel (validation on orig180).
CPU only, read-only on the route."""
import argparse
import collections
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
H = Path(__file__).resolve().parent
sys.path.insert(0, str(H))
import ext_common as EXT  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--route', required=True, choices=sorted(EXT.ROUTES)); ap.add_argument('--out', required=True)
    ap.add_argument('--compare-original'); a = ap.parse_args()
    out = Path(a.out).resolve(); meta_p = out.with_name(out.stem + '_meta.json')
    assert out.parent == H or H in out.parents, 'outputs only inside this package'
    assert not out.exists() and not meta_p.exists()
    t0 = time.time()
    info, sel, payload, idx = EXT.route_index(a.route)
    missing = sorted(set(sel) - set(idx))
    # fix2 (route ADDENDUM_1_GT_ALIGNMENT_ZH.md): episodes whose semantic replay failed the unchanged depth-alignment gate are excluded
    excl_p = Path(info['route']) / 'GT_ALIGNMENT_EXCLUSIONS.json'
    excluded = sorted(e['identity_sha256'] for e in json.loads(excl_p.read_text())['excluded']) if excl_p.exists() else []
    assert all(i in idx for i in excluded), 'excluded identity without a complete record'
    idx = {k: v for k, v in idx.items() if k not in set(excluded)}
    panel = EXT.build_panel(idx)
    meta = dict(schema='nav3r-und-ext360-panel-meta/v1', route=info, selection_episodes=len(sel), complete_episodes=len(idx) + len(excluded), missing_identities=missing,
                gt_alignment_excluded=excluded, gt_alignment_exclusions_sha256=(EXT.sha(excl_p) if excl_p.exists() else None),
                states=len(panel), visible_states=sum(bool(p['visible_target_ids']) for p in panel), observed_states=sum(p['source_observed_target'] for p in panel),
                scenes=len({p['scene'] for p in panel}), episodes_with_states=len({p['identity'] for p in panel}),
                stages=dict(collections.Counter(p['stage'] for p in panel)), categories=dict(collections.Counter(p['category'] for p in panel)),
                subsets=dict(collections.Counter(p['subset'] for p in panel)), run_resolution=dict(EXT.U.RESOLUTION), seconds=round(time.time() - t0, 1),
                rule='every label-slot state (first natural decision per 50-action slot, v2 select_rows) of every complete episode; fields = iou_e1p1 prepare_panel.py')
    if a.compare_original:
        orig = json.loads(Path(a.compare_original).read_text())
        ok = {(p['identity'], p['decision']): p for p in orig}; nk = {(p['identity'], p['decision']): p for p in panel}
        diffs = collections.Counter()
        for k in set(ok) | set(nk):
            if k not in ok or k not in nk:
                diffs['missing_state'] += 1; continue
            for f in set(ok[k]) | set(nk[k]):
                if ok[k].get(f) != nk[k].get(f):
                    diffs[f] += 1
        meta['compare_original'] = dict(original=a.compare_original, original_states=len(orig), built_states=len(panel), field_differences=dict(diffs),
                                        identical_rows=sum(ok[k] == nk[k] for k in set(ok) & set(nk)), identical_order=[(p['identity'], p['decision']) for p in orig] == [(p['identity'], p['decision']) for p in panel],
                                        identical_json=json.dumps(orig, sort_keys=True) == json.dumps(panel, sort_keys=True))
    out.write_text(json.dumps(panel, indent=1))
    meta['panel_sha256'] = EXT.sha(out)
    meta_p.write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: v for k, v in meta.items() if k not in ('run_resolution', 'missing_identities')}, indent=1))


if __name__ == '__main__':
    main()
