"""und_readout_common v1.1 (build-readout, 2026-10-07): = und_readout_common (v1, re-exported unchanged) + per-run resolution
of the label / GT directories from the run's newest VALIDATED completion file (lead request after the route v1.2 repair:
repaired runs keep partial v1.1 outputs next to fresh semantic_evaluation_v3_2[_rN] / gt_clouds_v2_1[_rN] dirs, so the v1
glob auto-detection could pick a stale partial dir).

Resolution per run dir d (route_index below), no guessing:
  1. completion_post_v1_2_<ts>.json files, newest <ts> first: the first with validated == true wins
     (label = label_out, GT = gt_out, its "run" must be d);
  2. else completion.json if validated == true (label = und.label_out, GT = und.gt_out);
  3. else: hard error (the run is listed; nothing is read from it).
Checks on the chosen dirs: label evaluation_complete.json schema v3.1 or v3.2 (nav3r-und-semantic-gt-complete/v3.1|v3.2),
status complete_snapshot, source_rows_sha256 == sha256(rollout/paired_evaluation.jsonl); every label row schema
nav3r-und-semantic-gt/v3.1|v3.2 of the same version; GT done.json present with the same source_rows_sha256 and (if it names
one) the same label_dir.  The completion file used (path, sha256, source) is attached to every episode and returned in
RESOLUTION for the provenance of R4 / R5 / R6.
"""
import json
import re
from pathlib import Path

from und_readout_common import *  # noqa: F401,F403  (v1 API unchanged)
import und_readout_common as _V1

LABEL_SCHEMAS = {'v3.1': ('nav3r-und-semantic-gt-complete/v3.1', 'nav3r-und-semantic-gt/v3.1'),
                 'v3.2': ('nav3r-und-semantic-gt-complete/v3.2', 'nav3r-und-semantic-gt/v3.2')}
_POST_RE = re.compile(r'^completion_post_v1_2_(\d+)\.json$')
RESOLUTION = {}   # run dir -> resolution record (filled by route_index)


class RunResolutionError(RuntimeError):
    pass


def resolve_run(d):
    d = Path(d)
    posts = []
    for p in d.glob('completion_post_v1_2_*.json'):
        m = _POST_RE.match(p.name)
        if not m:
            raise RunResolutionError(f'{d.name}: unexpected completion file name {p.name}')
        posts.append((int(m.group(1)), p))
    chosen = None
    for ts, p in sorted(posts, reverse=True):
        j = json.loads(p.read_text())
        if j.get('validated') is True:
            if 'run' in j and Path(j['run']).resolve() != d.resolve():
                raise RunResolutionError(f'{p} names another run: {j["run"]}')
            chosen = dict(source='completion_post_v1_2', file=str(p), label_subdir=j['label_out'], gt_subdir=j['gt_out'], post_version=j.get('post_version'))
            break
    if chosen is None:
        c = d / 'completion.json'
        j = json.loads(c.read_text()) if c.exists() else {}
        if j.get('validated') is True:
            chosen = dict(source='completion', file=str(c), label_subdir=j['und']['label_out'], gt_subdir=j['und']['gt_out'], post_version=None)
    if chosen is None:
        raise RunResolutionError(f'{d.name}: no validated completion file (completion_post_v1_2_*.json: {len(posts)}, completion.json validated: '
                                 f'{json.loads((d / "completion.json").read_text()).get("validated") if (d / "completion.json").exists() else "missing"})')
    chosen['sha256'] = _V1.sha256_file(chosen['file']); chosen['n_post_files'] = len(posts)
    rows_sha = _V1.sha256_file(d / 'rollout/paired_evaluation.jsonl')
    lab = d / chosen['label_subdir']; done = json.loads((lab / 'evaluation_complete.json').read_text())
    ver = next((v for v, (cs, _) in LABEL_SCHEMAS.items() if done.get('schema') == cs), None)
    if ver is None:
        raise RunResolutionError(f'{lab}: label completion schema {done.get("schema")} not in {[v[0] for v in LABEL_SCHEMAS.values()]}')
    if done.get('status') != 'complete_snapshot' or done.get('source_rows_sha256') != rows_sha:
        raise RunResolutionError(f'{lab}: label snapshot not complete / not of this run\'s paired rows')
    for name in done['results']:
        s = json.loads((lab / name).read_text()).get('schema')
        if s != LABEL_SCHEMAS[ver][1]:
            raise RunResolutionError(f'{lab / name}: row schema {s} != {LABEL_SCHEMAS[ver][1]}')
    gtd = d / chosen['gt_subdir']; gdone = json.loads((gtd / 'done.json').read_text())
    if gdone.get('source_rows_sha256') != rows_sha:
        raise RunResolutionError(f'{gtd}: GT clouds were not built from this run\'s paired rows')
    if gdone.get('label_dir') is not None and gdone['label_dir'] != chosen['label_subdir']:
        raise RunResolutionError(f'{gtd}: GT done.json names label dir {gdone["label_dir"]} != {chosen["label_subdir"]}')
    chosen.update(label_schema=ver, labeler_sha256=done.get('labeler_sha256'), gt_exporter_sha256=gdone.get('exporter_sha256'),
                  gt_schema=gdone.get('schema'), paired_rows_sha256=rows_sha)
    return chosen


def route_index(run_dirs, selection, gt_subdir=None, label_subdir=None):
    """v1 route_index, but each run's label / GT dirs come from resolve_run (explicit subdir arguments are refused);
    duplicates across runs are a hard error; every unresolvable run is reported together."""
    assert gt_subdir is None and label_subdir is None, 'v1.1 resolves label / GT dirs from the completion files only'
    idx, errors = {}, []
    RESOLUTION.clear()
    for d in sorted(Path(x) for x in run_dirs):
        try:
            res = resolve_run(d)
        except (RunResolutionError, FileNotFoundError, KeyError) as err:
            errors.append(f'{d.name}: {type(err).__name__}: {err}'); continue
        RESOLUTION[str(d)] = res
        part = _V1.route_index([d], selection, gt_subdir=res['gt_subdir'], label_subdir=res['label_subdir'])
        for ident, e in part.items():
            if ident in idx:
                raise RuntimeError(f'two complete records for {ident[:12]} ({idx[ident]["run_dir"]} / {d})')
            e['completion'] = dict(res)
            idx[ident] = e
    if errors:
        raise RunResolutionError('runs without a usable validated completion:\n  ' + '\n  '.join(errors))
    return idx
