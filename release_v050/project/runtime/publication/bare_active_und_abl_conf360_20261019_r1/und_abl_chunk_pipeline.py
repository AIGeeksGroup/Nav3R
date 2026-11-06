"""UND-ABL per-chunk pipeline (new file, 2026-10-19).  For one validated route shard (run dir):
  1. validate_scores(): the score_active_ref_v1.py output of that shard is complete -- one row for EVERY state the scorer's
     rule selects (last natural decision + first decision of each 50-action slot of the decision trace, re-derived here
     independently from records + active_decisions.jsonl) of EVERY complete identity, nothing else, same source point files;
  2. delete_frames(): only then delete that shard's bulky recorder frames understanding/observed_frames/<identity>/*.npz of the
     scored identities.  Every file is first checked against the recorder manifest (file name set and file_sha256); a deletion
     manifest (path, bytes, sha256, seq, consumed_by_scorer) is written and fsynced BEFORE the first unlink.  dry_run=True writes
     the manifest only (smoke).  Records, audits, recorder metadata (active_decisions.jsonl, observed_frames_manifest/,
     selected_points/), logs and scores are never touched.  If validation fails nothing is deleted.
Usage: und_abl_chunk_pipeline.py --tests | --validate RUN SCORES | --process RUN SCORES [--dry-run]"""
import collections, hashlib, json, os, shutil, sys, time
from pathlib import Path

RADII = ('0.05', '0.1', '0.15')


def sha_file(p, bs=1 << 22):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(bs), b''):
            h.update(b)
    return h.hexdigest()


def jsonl(path):
    """terminated lines only (a killed writer's partial last line is ignored)"""
    out = []
    with open(path) as f:
        for line in f:
            if line.endswith('\n') and line.strip():
                out.append(json.loads(line))
    return out


def complete_records(run):
    out = {}
    for f in sorted((Path(run) / 'rollout').glob('records_*.jsonl')):
        for r in jsonl(f):
            if r.get('status') == 'complete':
                assert r['identity_sha256'] not in out, ('identity complete twice in one shard', str(run))
                out[r['identity_sha256']] = r
    return out


def expected_states(run):
    """(records, {(identity, decision): row info}, {identity: frames consumed by the scorer}) with the scorer's selection rule"""
    run = Path(run)
    recs = complete_records(run)
    rows = jsonl(run / 'understanding' / 'active_decisions.jsonl')
    exp, consumed = {}, {}
    for ident, rec in recs.items():
        rr = sorted((r for r in rows if r['identity'] == ident), key=lambda r: r['decision'])
        assert [r['decision'] for r in rr] == list(range(len(rec['decision_trace']))), ('recorder rows != decision trace', ident)
        sel = {rr[-1]['decision']}; slots = set()
        for r in rr:
            slot = int(rec['decision_trace'][r['decision']]['step']) // 50
            if slot not in slots:
                sel.add(r['decision']); slots.add(slot)
        for r in rr:
            if r['decision'] in sel:
                exp[(ident, r['decision'])] = dict(points_sha256=r['points_sha256'], point_selected=bool(r['point_selected']),
                                                   last=r['decision'] == rr[-1]['decision'], observed_frame_count=int(r['observed_frame_count']))
        consumed[ident] = max(int(r['observed_frame_count']) for r in rr if r['decision'] in sel)
    return recs, exp, consumed


def validate_scores(run, sdir, scorer_sha=None):
    run = Path(run).resolve(); sdir = Path(sdir)
    c = json.loads((sdir / 'complete.json').read_text())
    recs, exp, consumed = expected_states(run)
    assert recs, ('no complete identity in the shard', str(run))
    assert Path(c['run']).resolve() == run, ('scores belong to another run', c['run'], str(run))
    assert c['episodes'] == len(recs) and c['states'] == len(exp), ('score counts', c['episodes'], len(recs), c['states'], len(exp))
    if scorer_sha is not None:
        assert c['scorer_sha256'] == scorer_sha, ('scorer sha256', c['scorer_sha256'])
    rows = jsonl(sdir / 'state_scores_ref.jsonl')
    keys = [(r['identity'], r['decision']) for r in rows]
    assert len(keys) == len(set(keys)), 'duplicate scored state'
    assert set(keys) == set(exp), ('scored states != expected states', len(set(keys) - set(exp)), len(set(exp) - set(keys)))
    for r in rows:
        e = exp[(r['identity'], r['decision'])]
        assert r['source_points_sha256'] == e['points_sha256'], ('source points sha256', r['identity'], r['decision'])
        assert bool(r['point_selected']) == e['point_selected'] and bool(r['last_natural_decision']) == e['last']
        assert isinstance(r['visible_ref'], bool) and isinstance(r['observed'], bool)
        assert set(r['orig']) == set(RADII)
        for which in ('native', 'deployed'):
            for rad in RADII:
                for scope in ('category', 'instance'):
                    for key in ('overlap', 'precision', 'recall'):
                        float(r['ref'][which][rad][scope][key])
                for key in ('f1', 'precision', 'recall', 'success'):
                    float(r['orig'][rad][which][key])
    last = collections.Counter(r['identity'] for r in rows if r['last_natural_decision'])
    assert set(last) == set(recs) and set(last.values()) == {1}, 'one last natural decision per identity'
    return dict(passed=True, episodes=len(recs), states=len(exp), identities=sorted(recs), consumed_frame_counts=consumed,
                scores_file=str(sdir / 'state_scores_ref.jsonl'), scores_sha256=sha_file(sdir / 'state_scores_ref.jsonl'),
                complete_json=c)


def frame_bytes(run):
    """bytes currently held in understanding/observed_frames of a run dir"""
    tot = 0
    root = Path(run) / 'understanding' / 'observed_frames'
    if root.is_dir():
        for d in os.scandir(root):
            if d.is_dir():
                for f in os.scandir(d.path):
                    if f.is_file():
                        tot += f.stat().st_size
    return tot


def delete_frames(run, identities, consumed, dry_run=False):
    run = Path(run).resolve(); u = run / 'understanding'
    mpath = run / ('frame_deletion_manifest' + ('.dryrun' if dry_run else '') + '.jsonl')
    assert not mpath.exists(), ('deletion manifest exists', str(mpath))
    plan = []
    for ident in identities:
        man = {m['file']: m for m in jsonl(u / 'observed_frames_manifest' / (ident + '.jsonl'))}
        fdir = u / 'observed_frames' / ident
        assert fdir.is_dir(), ('no frame dir', str(fdir))
        files = sorted(os.listdir(fdir))
        assert set(files) == set(man), ('frame files differ from the recorder manifest', ident, len(files), len(man))
        for fn in files:
            p = fdir / fn; b = p.stat().st_size; h = sha_file(p); m = man[fn]
            assert h == m['file_sha256'], ('frame sha256 differs from the recorder manifest: nothing deleted', str(p))
            plan.append(dict(path=str(p), bytes=b, sha256=h, identity=ident, seq=int(m['seq']), consumed_by_scorer=int(m['seq']) < int(consumed[ident])))
    with open(mpath, 'x') as f:
        for e in plan:
            f.write(json.dumps(e) + '\n')
        f.flush(); os.fsync(f.fileno())
    if not dry_run:
        for e in plan:
            os.unlink(e['path'])
        for ident in identities:
            d = u / 'observed_frames' / ident
            if d.is_dir() and not any(d.iterdir()):
                d.rmdir()
    left = sorted(p.name for p in (u / 'observed_frames').iterdir()) if (u / 'observed_frames').is_dir() else []
    return dict(dry_run=bool(dry_run), run=str(run), identities=list(identities), files=len(plan), bytes=sum(e['bytes'] for e in plan),
                consumed_files=sum(e['consumed_by_scorer'] for e in plan), unconsumed_files=sum(not e['consumed_by_scorer'] for e in plan),
                manifest=str(mpath), manifest_sha256=sha_file(mpath), remaining_frame_dirs=left, finished=time.time())


def process(run, sdir, delete=True, scorer_sha=None):
    """validate the shard's scores, then delete (or dry-run) its frames; result saved as RUN/chunk_pipeline.json"""
    run = Path(run).resolve(); out = run / 'chunk_pipeline.json'
    assert not out.exists(), ('chunk pipeline already done', str(out))
    v = validate_scores(run, sdir, scorer_sha)
    d = delete_frames(run, v['identities'], v['consumed_frame_counts'], dry_run=not delete)
    res = dict(passed=True, run=str(run), scores_dir=str(Path(sdir).resolve()), validation={k: x for k, x in v.items() if k != 'complete_json'},
               scorer_complete=v['complete_json'], deletion=d, finished=time.time())
    t = out.with_suffix('.tmp'); t.write_text(json.dumps(res, indent=1)); os.replace(t, out)
    return res


def _fixture(root, n_ids=2, n_dec=3, frames=4):
    """synthetic run + score dir with the real file layout (no simulator)"""
    import numpy as np
    run = root / 'run'; u = run / 'understanding'; (run / 'rollout').mkdir(parents=True); (u / 'selected_points').mkdir(parents=True)
    (u / 'observed_frames_manifest').mkdir(); sd = root / 'scores'; sd.mkdir()
    recs, rows, scores = [], [], []
    for k in range(n_ids):
        ident = ('%064x' % (k + 1)); (u / 'observed_frames' / ident).mkdir(parents=True)
        man = []
        for s in range(frames):
            p = u / 'observed_frames' / ident / ('f%d.npz' % s); np.savez_compressed(p, depth=np.full((4, 4), s + k, np.float32))
            man.append(dict(seq=s, file=p.name, file_sha256=sha_file(p)))
        (u / 'observed_frames_manifest' / (ident + '.jsonl')).write_text(''.join(json.dumps(m) + '\n' for m in man))
        trace = [dict(step=st) for st in (0, 30, 60)[:n_dec]]
        recs.append(dict(status='complete', identity_sha256=ident, decision_trace=trace))
        for d in range(n_dec):
            pp = u / 'selected_points' / ('%s_%04d.npz' % (ident, d)); np.savez_compressed(pp, native_world=np.zeros((1, 3)), selected_world=np.zeros((1, 3)))
            rows.append(dict(identity=ident, decision=d, points_sha256=sha_file(pp), point_selected=(d == 2), observed_frame_count=min(frames, d + 1)))
        for d in (0, 2)[:n_dec]:   # selection rule: decision 0 (slot 0), decision 2 (slot 1 first + last)
            if d >= n_dec: continue
            m = {key: 0.5 for key in ('overlap', 'precision', 'recall')}
            ref = {w: {r: {'category': dict(m), 'instance': dict(m)} for r in RADII} for w in ('native', 'deployed')}
            orig = {r: {w: dict(f1=0., precision=0., recall=0., success=False) for w in ('native', 'deployed')} for r in RADII}
            scores.append(dict(identity=ident, decision=d, last_natural_decision=d == n_dec - 1, point_selected=(d == 2), visible_ref=True,
                               observed=True, orig=orig, ref=ref, source_points_sha256=rows[-n_dec + d]['points_sha256']))
    (run / 'rollout' / 'records_x_1.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in recs) + '{"status": "comp')  # killed tail
    (u / 'active_decisions.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    (sd / 'state_scores_ref.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in scores))
    (sd / 'complete.json').write_text(json.dumps(dict(run=str(run.resolve()), episodes=n_ids, states=len(scores), scorer_sha256='S')))
    return run, sd


def tests(base=None):
    base = Path(base or Path(__file__).resolve().parent) / ('_chunk_pipeline_selftest_%d' % os.getpid())
    assert not base.exists(); checks = 0
    try:
        run, sd = _fixture(base / 'a')
        recs, exp, consumed = expected_states(run)
        assert set(exp) == {('%064x' % k, d) for k in (1, 2) for d in (0, 2)} and set(consumed.values()) == {3}; checks += 1
        v = validate_scores(run, sd, 'S'); assert v['states'] == 4; checks += 1
        for bad in ('sha', 'drop', 'extra'):
            run2, sd2 = _fixture(base / ('b_' + bad))
            rows = jsonl(sd2 / 'state_scores_ref.jsonl')
            if bad == 'sha': rows[0]['source_points_sha256'] = '0' * 64
            if bad == 'drop': rows = rows[1:]
            if bad == 'extra': rows.append(dict(rows[0], decision=1))
            (sd2 / 'state_scores_ref.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
            try:
                validate_scores(run2, sd2, 'S')
            except (AssertionError, KeyError):
                checks += 1; continue
            raise RuntimeError('bad scores accepted: ' + bad)
        try:
            validate_scores(run, sd, 'other-scorer')
        except AssertionError:
            checks += 1
        before = frame_bytes(run); assert before > 0
        r = process(run, sd, delete=False, scorer_sha='S')
        assert r['deletion']['dry_run'] and frame_bytes(run) == before and r['deletion']['files'] == 8; checks += 1
        assert r['deletion']['consumed_files'] == 6 and r['deletion']['unconsumed_files'] == 2; checks += 1
        try:
            process(run, sd, delete=True, scorer_sha='S')
        except AssertionError:
            checks += 1   # second processing of the same run refused
        run3, sd3 = _fixture(base / 'c')
        keep = [run3 / 'understanding' / 'active_decisions.jsonl', run3 / 'understanding' / 'observed_frames_manifest']
        r = process(run3, sd3, delete=True, scorer_sha='S')
        assert frame_bytes(run3) == 0 and r['deletion']['bytes'] == before and all(p.exists() for p in keep); checks += 1
        assert not any((run3 / 'understanding' / 'observed_frames').iterdir()) and len(list((run3 / 'understanding' / 'selected_points').iterdir())) == 6; checks += 1
        assert len(jsonl(Path(r['deletion']['manifest']))) == 8; checks += 1
        run4, sd4 = _fixture(base / 'd')   # corrupted frame -> nothing deleted
        f = sorted((run4 / 'understanding' / 'observed_frames' / ('%064x' % 2)).iterdir())[0]; f.write_bytes(b'x')
        b4 = frame_bytes(run4)
        try:
            process(run4, sd4, delete=True, scorer_sha='S')
        except AssertionError:
            assert frame_bytes(run4) == b4 and not (run4 / 'chunk_pipeline.json').exists(); checks += 1
        else:
            raise RuntimeError('corrupted frame deleted')
    finally:
        shutil.rmtree(base, ignore_errors=True)   # the fixture tree is created by this test only
    return dict(passed=True, checks=checks)


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[:1] == ['--tests']: print(json.dumps(tests()))
    elif a[:1] == ['--validate']: print(json.dumps({k: v for k, v in validate_scores(a[1], a[2]).items() if k != 'complete_json'}))
    elif a[:1] == ['--process']: print(json.dumps(process(a[1], a[2], delete='--dry-run' not in a)['deletion']))
    else: raise SystemExit(__doc__)
