"""build-p1 TEST (review-redo RISK-2, GPU 5 small): crash mid-episode + resume of p1_stream_rows_v2_1.py.
A: run with --test-crash-after N (crash inside the 2nd episode) -> must exit non-zero, 1st episode published, 2nd only .tmp_.
B: resume without the flag -> 1st skipped, stale tmp removed, 2nd recomputed by a NEW run_id.
C: clean run into another dir.  The resumed rows must equal the clean rows structurally (keys, ranks, cluster sizes) and the
loader must accept them; corrupted copies (foreign run_id row, legacy shard file, cfeat length) must be refused.
Usage: tests/t_crash_resume_v2_1.py --episodes a,b --backbone PT --pointsem PT --out-json FILE"""
import argparse, json, shutil, subprocess, sys
from pathlib import Path
import numpy as np
PKG = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(PKG))
import p1v2_1_rows as RW  # noqa: E402


def run(out, eps, bb, ps, extra=()):
    cmd = [sys.executable, str(PKG / 'p1_stream_rows_v2_1.py'), '--backbone-state', bb, '--pointsem', ps, '--label-stub', '--out', str(out), '--episodes', eps, '--check-proposer', '0'] + list(extra)
    p = subprocess.run(cmd, capture_output=True, text=True); return p.returncode, (p.stdout + p.stderr)[-600:]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--episodes', required=True); ap.add_argument('--backbone', required=True); ap.add_argument('--pointsem', required=True); ap.add_argument('--out-json', required=True)
    a = ap.parse_args(); base = PKG / 'tests' / 'crash_resume'; R = {}
    if base.exists(): shutil.rmtree(base)
    res_dir, clean_dir = base / 'resumed', base / 'clean'
    first, second = sorted(a.episodes.split(','))
    rc, log = run(res_dir, a.episodes, a.backbone, a.pointsem, ['--test-crash-after', '9'])
    pub = RW.published(res_dir); tmps = sorted(p.name for p in (res_dir / 'episodes').iterdir() if p.name.startswith('.tmp_'))
    R['A_crash'] = dict(returncode=rc, crashed='TEST CRASH' in log, published=[i[:12] for i in sorted(pub)], tmp_dirs=[t[:17] for t in tmps])
    try:
        RW.load_rows(res_dir); R['A_loader_after_crash'] = dict(accepted_episodes=len(RW.load_rows(res_dir)[1]))
    except Exception as e:
        R['A_loader_after_crash'] = dict(error=str(e)[:120])
    rid_first = json.load(open(res_dir / 'episodes' / first / 'done.json'))['run_id'] if first in pub else None
    rc2, log2 = run(res_dir, a.episodes, a.backbone, a.pointsem)
    pub2 = RW.published(res_dir); tmps2 = [p.name for p in (res_dir / 'episodes').iterdir() if p.name.startswith('.tmp_')]
    rids = {i: json.load(open(res_dir / 'episodes' / i / 'done.json'))['run_id'] for i in pub2}
    R['B_resume'] = dict(returncode=rc2, published=len(pub2), tmp_left=len(tmps2), first_kept_old_run_id=(rids.get(first) == rid_first), second_new_run_id=(rids.get(second) != rid_first), log_head=log2.splitlines()[0][:200] if log2 else '')
    rc3, _ = run(clean_dir, a.episodes, a.backbone, a.pointsem)
    d1, e1, c1, X1 = RW.load_rows(res_dir); d2, e2, c2, X2 = RW.load_rows(clean_dir)
    sig = lambda cl: sorted((r['key'], r['rank'], r['n']) for r in cl)
    h1 = {(r['key'], r['rank']): np.array(r['hand']) for r in c1}; h2 = {(r['key'], r['rank']): np.array(r['hand']) for r in c2}
    common = set(h1) & set(h2)
    per = lambda cl, ident: sorted((r['key'], r['rank'], r['n']) for r in cl if r['identity'] == ident)
    R['C_compare'] = dict(clean_rc=rc3, decision_keys_equal=sorted(d1) == sorted(d2), clusters_resumed=len(c1), clusters_clean=len(c2), cluster_signature_equal=sig(c1) == sig(c2),
                          first_episode_untouched_by_resume_equal=per(c1, first) == per(c2, first), second_episode_equal=per(c1, second) == per(c2, second),
                          hand_max_abs_diff=(max(float(np.abs(h1[k] - h2[k]).max()) for k in common) if common else None),
                          note=('PTv3 encoding is not bitwise deterministic run to run (tests/t_encode_equal.json) and M5t09 protection feeds back the probabilities, '
                                'so cluster rows of two independent runs may differ slightly; the episode published BEFORE the crash (never touched by the resume) '
                                'is the control: if it differs from the clean run as well, the differences are run-to-run nondeterminism, not resume corruption'))
    R['C_compare']['differences_explained_by_nondeterminism'] = bool(R['C_compare']['cluster_signature_equal'] or not R['C_compare']['first_episode_untouched_by_resume_equal'])
    # corruption checks on scratch copies (own test outputs)
    bad = {}
    for name in ('foreign_run_id', 'legacy_shard', 'cfeat_len'):
        cp = base / f'corrupt_{name}'; shutil.copytree(res_dir, cp); e = cp / 'episodes' / second
        if name == 'foreign_run_id':
            rows = [json.loads(l) for l in open(e / 'decisions.jsonl')]; rows[0]['run_id'] = 'deadbeef'; open(e / 'decisions.jsonl', 'w').write(''.join(json.dumps(r) + '\n' for r in rows))
        elif name == 'legacy_shard':
            (cp / 'decisions_shard00.jsonl').write_text('{}\n')
        else:
            F = np.load(e / 'cfeat.npy'); np.save(e / 'cfeat.npy', np.concatenate([F, F[:1]]) if len(F) else np.zeros((1, 1088), np.float32))
        try:
            RW.load_rows(cp); bad[name] = 'ACCEPTED (BAD)'
        except Exception as ex:
            bad[name] = 'refused: ' + str(ex)[:80]
        shutil.rmtree(cp)
    R['D_corruption_refused'] = bad
    R['PASS'] = bool(R['A_crash']['returncode'] != 0 and R['A_crash']['crashed'] and len(R['A_crash']['published']) == 1 and len(R['A_crash']['tmp_dirs']) == 1
                     and rc2 == 0 and R['B_resume']['published'] == 2 and R['B_resume']['tmp_left'] == 0 and R['B_resume']['first_kept_old_run_id'] and R['B_resume']['second_new_run_id']
                     and R['C_compare']['decision_keys_equal'] and all(v.startswith('refused') for v in bad.values()))
    R['PASS_criterion'] = ('crash -> non-zero exit, 1 published + 1 tmp; resume -> 2 published, 0 tmp, untouched episode keeps its run_id, the crashed one gets a '
                           'new run_id; decision keys equal to a clean run; loader refuses foreign run_id / legacy shard / cfeat length; cluster-row equality is '
                           'reported (not required) because of PTv3 nondeterminism, see C_compare')
    json.dump(R, open(a.out_json, 'w'), indent=1); print(json.dumps(R, indent=1))


if __name__ == '__main__':
    main()
