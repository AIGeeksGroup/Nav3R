"""UND-ABL smoke checks (new file, 2026-10-19).  Read-only on everything outside this package.
  --worker-tests : CPU tests of the ablation worker's own control code, extracted (AST, not re-implemented) from the read-only
                   bare_paper_ablations_20261012_r2/e1p1abl_worker_entry_v1.py patch text: feature shuffle / zero / none, and the
                   wrong-scene donor rule for every CONF360 episode x donor rank (donor scene != episode scene, distinct donors).
  --check        : after `setup_and_run_und_abl.py smoke`: per smoke arm, recorder completeness, the arm control acting
                   (raw source, ws donor scene, nogate insertions without the MTU3D comparison, fshuf control, every-observation
                   commits on rotations), recorder point_selected vs audit, chunk scoring (dry-run deletion manifest), GPU peaks,
                   and the frame-deletion code path on a COPY of one smoke run (original untouched).  Writes smoke_check.json.
Usage: <mtu3d python> und_abl_smoke_check.py --worker-tests | <habitat python> und_abl_smoke_check.py --check [--copy-test-arm abl_raw]"""
import ast, collections, hashlib, json, shutil, sys, textwrap, time
from pathlib import Path

sys.dont_write_bytecode = True
H = Path(__file__).resolve().parent; PUB = H.parent
sys.path.insert(0, str(H))
ABL = PUB / 'bare_paper_ablations_20261012_r2'; CONF = PUB / 'bare_active_osg_conf360_20261012_r1'
WORKER = ABL / 'e1p1abl_worker_entry_v1.py'; WORKER_SHA = '1d8e9ec145925649b804c550c3a7dd49fe21fcaa6a79e7b7e08ae38b713f6cac'
CATALOG = PUB / 'paper_ws_bank_20261012/ws_catalog.json'; CATALOG_SHA = 'c2eb5af64b0ed0146a05237cca86d8c21437622d2f3c499ecf6f5ec7bfa8d863'
ARMS = ('abl_raw', 'abl_ws1', 'abl_ws2', 'abl_ws3', 'abl_nogate', 'abl_fshuf', 'abl_everyobs')


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def worker_block():
    """the ablation-setup code block of the worker wrapper (the patch() text inserted before 'model.stage2_runner = ...')"""
    assert sha(WORKER) == WORKER_SHA
    tree = ast.parse(WORKER.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, 'id', None) == 'patch' and len(node.args) == 3:
            a0, a1 = node.args[0], node.args[1]
            if isinstance(a0, ast.Constant) and a0.value == '    model.stage2_runner = stage2_runner\n':
                return textwrap.dedent(a1.value)
    raise AssertionError('ablation setup block not found')


def extract(block, names):
    tree = ast.parse(block)
    nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    assert sorted(n.name for n in nodes) == sorted(names), [n.name for n in nodes]
    return ast.Module(body=nodes, type_ignores=[])


def worker_tests():
    import numpy as np, torch
    block = worker_block(); mod = extract(block, ['nav3r_p1_control', 'NAV3R_WrongScene'])
    code = compile(ast.fix_missing_locations(mod), '<e1p1abl_worker_entry_v1.py ablation block>', 'exec')
    res = {}
    feats = torch.arange(200 * 4, dtype=torch.float32).reshape(200, 4); locs = torch.zeros((200, 3))
    cache = dict(highres_backbone_features=feats, highres_point_locs=locs)
    for ctl in ('feature_shuffle', 'ptv3_zero', 'none', 'nogate'):
        ns = dict(torch=torch, hashlib=hashlib, np=np, json=json, NAV3R_P1C=ctl); exec(code, ns)
        f = ns['nav3r_p1_control']
        c1 = f(cache, 'id-a', 4); c2 = f(cache, 'id-a', 4); c3 = f(cache, 'id-a', 5)
        assert torch.equal(cache['highres_backbone_features'], feats) and f(None, 'id-a', 4) is None
        if ctl == 'feature_shuffle':
            x = c1['highres_backbone_features']
            assert c1 is not cache and c1['highres_point_locs'] is locs and not torch.equal(x, feats)
            assert torch.equal(torch.sort(x[:, 0]).values, feats[:, 0]) and torch.equal(x[:, 1] - x[:, 0], feats[:, 1] - feats[:, 0])  # rows permuted intact
            assert torch.equal(x, c2['highres_backbone_features']) and not torch.equal(x, c3['highres_backbone_features'])
            res[ctl] = dict(permuted=True, rows_intact=True, deterministic_per_identity_decision=True, fixed_points=int((x[:, 0] == feats[:, 0]).sum()))
        elif ctl == 'ptv3_zero':
            assert float(c1['highres_backbone_features'].abs().sum()) == 0.0 and c1['highres_point_locs'] is locs
            res[ctl] = dict(zeroed=True)
        else:
            assert c1 is cache; res[ctl] = dict(identity=True)
    assert sha(CATALOG) == CATALOG_SHA
    ns = dict(torch=torch, hashlib=hashlib, np=np, json=json, NAV3R_P1C='wrong_scene_1'); exec(code, ns)
    ws = [ns['NAV3R_WrongScene'](str(CATALOG), CATALOG_SHA, k) for k in (1, 2, 3)]
    eps = json.loads((H / 'selection360.json').read_text())['episodes']; n = 0; files = set()
    for e in eps:
        donors = [w.donor(e['identity_sha256'], str(e['object_category']).strip().lower()) for w in ws]
        assert len({d['identity'] for d in donors}) == 3, ('donor ranks not distinct', e['identity_sha256'])
        for d in donors:
            assert d['scene'] != str(e['scene_id']).split('/')[-1].split('.')[0], ('donor from the episode scene: the worker would abort', e['identity_sha256'])
            files.update(x['file'] for x in d['decisions']); n += 1
    missing = [f for f in files if not Path(f).is_file()]
    assert not missing, ('donor bank files missing', missing[:3])
    res['wrong_scene'] = dict(episodes=len(eps), donor_assignments=n, all_donor_scenes_differ=True, distinct_ranks=True, donor_files_referenced=len(files), donor_files_present=True)
    return dict(passed=True, worker_sha256=WORKER_SHA, **res)


def jl(p): return [json.loads(l) for l in open(p) if l.endswith('\n') and l.strip()]


def records(run):
    out = {}
    for f in sorted((run / 'rollout').glob('records_*.jsonl')):
        for r in jl(f):
            if r.get('status') == 'complete': out[r['identity_sha256']] = r
    return out


def conf_e1p1_record(ident):
    for f in sorted(CONF.glob('e1p1/runs/*/rollout/records_*.jsonl')):
        with open(f) as fh:
            for l in fh:
                if ident in l:
                    r = json.loads(l)
                    if r.get('identity_sha256') == ident and r.get('status') == 'complete': return r
    return None


def turn_commits(rec):
    n = 0; t = 0
    for a in rec.get('action_trace') or []:
        if str(a.get('action', '')).upper().startswith('TURN'):
            t += 1; u = a.get('navigation_point_update') or {}
            if u.get('point_map_commit_requested'): n += 1
    return dict(turn_actions=t, turn_actions_with_point_map_commit=n)


def check(copy_arm='abl_raw'):
    import und_abl_chunk_pipeline as CP
    cat = json.loads(CATALOG.read_text())['categories']; out = {}; ok = True
    for arm in ARMS:
        ad = H / ('smoke_' + arm); runs = sorted(p for p in (ad / 'runs').iterdir() if p.is_dir()) if (ad / 'runs').exists() else []
        if not runs:
            out[arm] = dict(ran=False); ok = False; continue
        run = runs[-1]; r = dict(run=str(run)); spec = json.loads((ad / 'package_config.json').read_text())['arms'][arm]
        try:
            comp = json.loads((run / 'completion.json').read_text()); r['completion'] = {k: comp.get(k) for k in ('exit_code', 'decision', 'decisions', 'gpu', 'gpu_mib_peak', 'arm_audit')}
            r['minutes'] = round((comp['finished'] - json.loads((run / 'launch.json').read_text())['started']) / 60, 1)
            assert comp['decision'] == 'ok' and json.loads((run / 'capture_validation.json').read_text())['passed']
            recs = records(run); assert len(recs) == 1; ident, rec = next(iter(recs.items()))
            rows = jl(run / 'understanding' / 'active_decisions.jsonl'); aud = {int(x['decision_index']): x for x in jl(run / 'actual_execution_audit.jsonl')}
            man = jl(run / 'understanding' / 'observed_frames_manifest' / (ident + '.jsonl'))
            frames = sorted((run / 'understanding' / 'observed_frames' / ident).iterdir())
            assert len(rows) == len(rec['decision_trace']) == len(aud) and [x['decision'] for x in sorted(rows, key=lambda x: x['decision'])] == list(range(len(rows)))
            assert len(man) == len(frames) and all(Path(x['points_path']).is_file() for x in rows) and max(x['observed_frame_count'] for x in rows) <= len(man)
            r['recorder'] = dict(decisions=len(rows), frames=len(man), frame_bytes=CP.frame_bytes(run), point_selected=sum(x['point_selected'] for x in rows),
                                 selected_points_files=len(list((run / 'understanding' / 'selected_points').glob('*.npz'))))
            for x in rows:
                a = aud[x['decision']]
                assert bool(x['point_selected']) == (bool(a['p1_proposal_inserted']) and x['decision'] >= 4)
            p1 = [d['details'].get('p1_audit') or {} for d in rec['decision_trace']]
            r['p1'] = [dict(decision=k, reason=a.get('reason'), best_q=a.get('best_q'), p_raw=a.get('p_raw_best'), inserted=aud[k]['p1_proposal_inserted'],
                            point_selected=next(x['point_selected'] for x in rows if x['decision'] == k)) for k, a in enumerate(p1)]
            assert all(a['p1_control'] == spec['ablation']['p1_control'] and a['point_control'] == spec['point_control'] for a in aud.values())
            r['route'] = dict(steps=rec['steps'], decisions=rec['decision_count'], success_010m=rec.get('success_010m'), stop_called=rec['stop_called'],
                              point_source_mode=rec.get('point_source_mode'), candidate_local_control_mode=rec.get('candidate_local_control_mode'),
                              zplusm_navigation_update_schedule=rec.get('zplusm_navigation_update_schedule'),
                              navigation_point_map_commit_requests=rec.get('navigation_point_map_commit_requests'),
                              navigation_successful_point_updates=rec.get('navigation_successful_point_updates'))
            ref = conf_e1p1_record(ident)
            if ref is not None:
                r['conf360_e1p1_same_identity'] = dict(steps=ref['steps'], decisions=ref['decision_count'], success_010m=ref.get('success_010m'),
                                                       zplusm_navigation_update_schedule=ref.get('zplusm_navigation_update_schedule'),
                                                       navigation_point_map_commit_requests=ref.get('navigation_point_map_commit_requests'), **turn_commits(ref))
            c = spec['ablation']
            if arm == 'abl_raw':
                assert rec['candidate_local_control_mode'] == 'raw_rgbd_ptv3'
                r['control_acts'] = dict(raw_source=True, point_source_mode=rec.get('point_source_mode'))
            elif c['p1_control'].startswith('wrong_scene'):
                k = int(c['p1_control'][-1]); pool = cat[rec['object_category'].strip().lower()]
                want = sorted(pool, key=lambda e: hashlib.sha256(('nav3r-ws-donor-v1|%s|%s' % (ident, e['identity'])).encode()).hexdigest())[k - 1]
                donors = [a['ws_donor'] for a in aud.values() if a.get('ws_donor')]
                assert donors and all(d['donor_identity'] == want['identity'] and d['donor_scene'] == want['scene'] != rec['scene_id'] for d in donors)
                r['control_acts'] = dict(donor_identity=want['identity'], donor_scene=want['scene'], episode_scene=rec['scene_id'], decisions_with_donor=len(donors))
            elif c['p1_control'] == 'nogate':
                reasons = collections.Counter(x['reason'] for x in r['p1'])
                assert not (set(reasons) & {'below_theta_q', 'persistence_pending', 'mtu3d_more_confident'}), reasons
                assert all(a['p1_constants']['theta_q'] == 0.0 and a['p1_constants']['persist'] == 1 for a in aud.values())
                below = [x for x in r['p1'] if x['inserted'] and x['p_raw'] is not None and x['best_q'] is not None and x['best_q'] <= x['p_raw']]
                lowq = [x for x in r['p1'] if x['inserted'] and x['best_q'] is not None and x['best_q'] < 0.6]
                r['control_acts'] = dict(reasons=dict(reasons), inserted=sum(x['inserted'] for x in r['p1']), inserted_with_q_le_praw=len(below),
                                         inserted_with_q_below_0_6=len(lowq), note='q <= P_raw insertions demonstrate the dropped MTU3D comparison (0 possible on one route)')
            elif c['p1_control'] == 'feature_shuffle':
                r['control_acts'] = dict(p1_control_in_every_audit_row=True, permutation='CPU worker test (setup_tests.json worker_control_tests)')
            elif c.get('update_schedule') == 'every_observation':
                assert rec['zplusm_navigation_update_schedule'] == 'every_observation'
                tc = turn_commits(rec); assert tc['turn_actions_with_point_map_commit'] > 0
                r['control_acts'] = dict(update_schedule=rec['zplusm_navigation_update_schedule'], **tc)
            cp = json.loads((run / 'chunk_pipeline.json').read_text())
            assert cp['passed'] and cp['deletion']['dry_run'] and CP.frame_bytes(run) == r['recorder']['frame_bytes'] > 0
            r['scoring'] = dict(states=cp['validation']['states'], dry_run_manifest_files=cp['deletion']['files'], dry_run_bytes=cp['deletion']['bytes'],
                                consumed_files=cp['deletion']['consumed_files'], scorer_seconds=round(cp['scorer_complete']['seconds'], 1))
            sc = jl(Path(cp['scores_dir']) / 'state_scores_ref.jsonl')
            r['scoring']['last_state'] = [dict(decision=x['decision'], visible_ref=x['visible_ref'], point_selected=x['point_selected']) for x in sc if x['last_natural_decision']]
            r['passed'] = True
        except Exception as e:
            r['passed'] = False; r['error'] = repr(e); ok = False
        out[arm] = r
    # deletion code path on a COPY of one smoke run (the original keeps its frames)
    try:
        src = Path(out[copy_arm]['run']); dst = H / 'smoke_deletion_test' / (copy_arm + '_' + src.name)
        assert not dst.exists(); dst.parent.mkdir(exist_ok=True)
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns('chunk_pipeline.json', 'frame_deletion_manifest*'))
        cp = json.loads((src / 'chunk_pipeline.json').read_text())
        before_src = CP.frame_bytes(src); before = CP.frame_bytes(dst)
        d = CP.delete_frames(dst, cp['validation']['identities'], cp['validation']['consumed_frame_counts'], dry_run=False)
        assert CP.frame_bytes(dst) == 0 and d['bytes'] == before == before_src == CP.frame_bytes(src) and not d['dry_run']
        assert (dst / 'understanding' / 'active_decisions.jsonl').exists() and any((dst / 'understanding' / 'observed_frames_manifest').iterdir())
        assert len(jl(Path(d['manifest']))) == d['files']
        out['deletion_copy_test'] = dict(passed=True, copy=str(dst), files=d['files'], bytes=d['bytes'], original_untouched=True, manifest=d['manifest'])
    except Exception as e:
        out['deletion_copy_test'] = dict(passed=False, error=repr(e)); ok = False
    res = dict(passed=ok, checked=time.time(), arms=out)
    (H / 'smoke_check.json').write_text(json.dumps(res, indent=1, default=str))
    return res


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[:1] == ['--worker-tests']:
        print(json.dumps(worker_tests()))
    elif a[:1] == ['--check']:
        r = check(a[a.index('--copy-test-arm') + 1] if '--copy-test-arm' in a else 'abl_raw')
        print(json.dumps({k: (v.get('passed'), v.get('error')) for k, v in r['arms'].items()}))
        sys.exit(0 if r['passed'] else 1)
    else:
        raise SystemExit(__doc__)
