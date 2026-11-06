"""v1_1 (components_v1_1 / run_redo_closedloop_v1_1 / validate v1_1; + MINOR-1 negative tests).
Dry-run / static tests of the REDO closed-loop package (no simulator, no GPU).  Run AFTER `setup` (needs package_config.json).
  1. byte-identical copies == their source packages and pinned sha256;
  2. every package .py compiles; components file loads (deep) and the derived arms == package_config arms;
  3. F4 patch: each anchor occurs exactly once in f3_head_infer.py, the patched module compiles;
  4. runner entry dry run (NAV3R_DEPTHSPIN_DRYRUN) for the configured rule + one variant of every rule family (repr embedding),
     the patched runner compiles; patched text for the configured rule kept in tests/dryrun/;
  5. worker entries dry run (NAV3R_REDO_DRYRUN) per arm with the real arm spec: all anchors exactly once, compiles; patched
     worker texts kept in tests/dryrun/;
  6. grep: no hard-coded OLD component path / value in any authored code file (components_OLDPLACEHOLDER.json is data);
  7. scheduler env for every arm: no teacher / capture vars, confirm rule / bfix / component map present, GPU 5 refused.
Usage (WORKER python = physbench-objectnav-mtu3d, it has torch for the deep components check; the runner dry run uses the
habitat driver python, the worker dry runs the worker python): tests/test_dryrun_v1.py [--json tests/dryrun_result_v1.json]"""
import hashlib, json, os, re, subprocess, sys
from pathlib import Path

sys.dont_write_bytecode = True
T = Path(__file__).resolve().parent; P = T.parent
sys.path.insert(0, str(P))
import components_v1_1 as CV  # noqa: E402
import f4_head_patch as F4  # noqa: E402
import run_redo_closedloop_v1_1 as S  # noqa: E402

DRIVER_PY = S.R / 'physbench_envs/envs/physbench-objectnav-habitat39/bin/python'   # runner interpreter ($driver)

AUTHORED = ['components_v1_1.py', 'f4_head_patch.py', 'e1_worker_entry_redo_v1.py', 'f3_worker_entry_redo_v1.py', 'p1_worker_entry_redo_v1.py',
            'run_redo_closedloop_v1_1.py', 'redo_closedloop_validate_v1_1.py', 'redo_closedloop_compare_v1.py', 'smoke_driver_v1_1.py', 'status_line_v1.py',
            'tests/test_dryrun_v1_1.py', 'tests/test_f4_cpu_v1.py', 'tests/test_components_null_v1_1.py']
FORBIDDEN = ['bare_f3_input_fusion_20260919', 'bare_s1_pointsem_finetune_20260921', 'runs_strict/', 's1_ft_e2', 'verifier_ft_e2', 'best_head.pt', 'best_pointsem.pt',
             'best_backbone.pt', 'verifier_mlp_hand_ptv3', 'calibration.json', '54.21', '1.2908495664596558', '3.1944684982299805', '0.3590289485938021',
             '1.5542562110858977', "'theta_q': 0.8", '"theta_q": 0.8', 'theta_q=0.8', 'tau_keep=0.9', '"tau_keep": 0.9', 'STOP_FLAGS']
ALLOW_IN = {'tests/test_dryrun_v1_1.py': FORBIDDEN, 'tests/test_components_null_v1_1.py': FORBIDDEN, 'tests/test_f4_cpu_v1.py': ['bare_f3_input_fusion_20260919', 'runs_strict/', 'best_head.pt']}  # the F4 test reads old data on purpose


def run(cmd, env):
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    return p.returncode, (p.stdout + p.stderr)[-2000:]


def main():
    res = dict(ok=True, checks={})
    c = json.loads((P / 'package_config.json').read_text())
    def check(name, cond, info=None):
        res['checks'][name] = dict(ok=bool(cond), info=info)
        res['ok'] &= bool(cond)
    # 1
    for f, (src, h) in S.IDENTICAL.items():
        check(f'identical:{f}', CV.sha_file(P / f) == h == CV.sha_file(src / f), h[:12])
    # 2
    check('setup:analysis_pinned', all(CV.sha_file(P / f) == h for f, h in c['analysis_sha256'].items()), sorted(c['analysis_sha256']))
    for f in AUTHORED + ['depthspin_validate_v1.py']:
        if (P / f).exists():
            try:
                compile((P / f).read_text(), f, 'exec'); check(f'compile:{f}', True)
            except SyntaxError as e:
                check(f'compile:{f}', False, str(e))
    comp = CV.load(c['components']['file'], deep=True)
    check('components:derive_arms==package_config', CV.derive_arms(comp) == c['arms'])
    check('components:maps==package_config', all(CV.component_map(comp, a, s, c['code_sha256']) == c['component_maps'][a] for a, s in c['arms'].items()))
    # 3
    src = (P / 'f3_head_infer.py').read_text()
    counts = {a[:50]: src.count(a) for a, _, _ in F4.PATCHES}
    mod = F4.load_f3_head_module(P / 'f3_head_infer.py', c['code_sha256']['f3_head_infer.py'])
    check('f4:anchors_once', all(v == 1 for v in counts.values()), counts)
    check('f4:module', mod.NAV3R_F4_PATCHED and hasattr(mod, 'F3Head'), mod.NAV3R_F4_PATCHED_SHA256)
    # 4
    out = T / 'dryrun'; out.mkdir(exist_ok=True)
    base_env = {k: v for k, v in os.environ.items() if not k.startswith(('NAV3R_', 'OBJECTNAV_'))}
    base_env.update(PYTHONDONTWRITEBYTECODE='1', NAV3R_NAVFIX_AUDIT_PATH='/dev/shm/nav3r_redo_cl_dryrun_navmesh.jsonl', NAV3R_DEPTHSPIN_AUDIT_PATH='/dev/shm/nav3r_redo_cl_dryrun_depth.jsonl',
                    NAV3R_NAVFIX_REQUEST_ROOT='/dev/shm/nav3r_redo_cl_dryrun_req', NAV3R_BFIX='a+b')
    rules = [('configured', c['redo']['confirm_rule'])] + [(n, r) for n, r in (('radius_inf', {'name': 'radius', 'prm': None}), ('box', {'name': 'box', 'prm': 0.25}),
                                                                                 ('halfdiag', {'name': 'halfdiag', 'prm': 1.5}), ('memid', {'name': 'memid'}))]
    for name, rule in rules:
        dst = out / 'patched_runner_configured.py' if name == 'configured' else Path(f'/dev/shm/nav3r_redo_cl_dryrun_runner_{name}.py')
        env = dict(base_env, NAV3R_CONFIRM_RULE=json.dumps(rule, sort_keys=True), NAV3R_COMPONENT_SHAS=json.dumps(c['component_maps']['p3mh'], sort_keys=True), NAV3R_DEPTHSPIN_DRYRUN=str(dst))
        rc, log = run([str(DRIVER_PY), str(P / 'redo_runner_entry_v1.py')], env)
        ok = rc == 0 and 'patched runner compiled' in log and dst.exists() and f'NAV3R_CONFIRM = {rule!r}' in dst.read_text()
        check(f'runner_dryrun:{name}', ok, log.strip().splitlines()[-1] if log.strip() else log)
        if name != 'configured' and dst.exists():
            dst.unlink()
    # 5
    for arm, spec in c['arms'].items():
        dst = out / f'patched_worker_{arm}.py'
        env = dict(base_env, NAV3R_BARE_ARM=arm, NAV3R_BARE_ARM_SPEC=json.dumps(spec, sort_keys=True), NAV3R_REDO_DRYRUN=str(dst))
        rc, log = run([str(S.WORKER_PY), str(P / spec['worker_entry'])], env)
        t = dst.read_text() if dst.exists() else ''
        extra = dict(E1=['redo_components_sha256'], head_q_dec=['load_f3_head_module', 'f3_qfeat_rounding', 'redo_components_sha256'],
                     p3mh=['load_f3_head_module', 'nav3r_p1_constants', 'mh_protect_update(cumulative.points', 'NAV3R_MH = ', 'redo_components_sha256'])[arm]
        check(f'worker_dryrun:{arm}', rc == 0 and 'compiled' in log and all(x in t for x in extra) and 'from f3_head_infer import' not in t, log.strip().splitlines()[-1] if log.strip() else log)
    # 6
    hits = {}
    for f in AUTHORED:
        if not (P / f).exists(): continue
        txt = (P / f).read_text(); allow = ALLOW_IN.get(f, [])
        h = [pat for pat in FORBIDDEN if pat not in allow and pat in txt]
        if h: hits[f] = h
    check('grep:no_old_component_paths_or_values', not hits, hits)
    # 7
    envs = {}
    for arm in c['arms']:
        out_, env, text, prov, flags = S.config(arm, 4, f'dryrun_{arm}')
        envs[arm] = all(k not in env for k in ('NAV3R_TEACHER_PATH', 'NAV3R_CAPTURE_ROOT')) and json.loads(env['NAV3R_CONFIRM_RULE']) == c['redo']['confirm_rule'] \
            and env['NAV3R_BFIX'] == 'a+b' and json.loads(env['NAV3R_COMPONENT_SHAS']) == c['component_maps'][arm] and ' '.join(flags) in text and env['OBJECTNAV_V26_EVAL_SPLIT'] == 'val'
    check('scheduler:env', all(envs.values()), envs)
    check('scheduler:config_written_by_v1_1', c.get('scheduler') == 'run_redo_closedloop_v1_1.py', c.get('scheduler'))
    nt = subprocess.run([str(S.WORKER_PY), str(T / 'test_components_null_v1_1.py')], capture_output=True, text=True, env=dict(base_env))
    check('components_v1_1:null_source_tests', nt.returncode == 0, (nt.stdout + nt.stderr)[-1500:])
    try:
        S.config('E1', 5, 'dryrun_gpu5'); check('scheduler:gpu5_refused', False)
    except AssertionError:
        check('scheduler:gpu5_refused', True)
    print(json.dumps(res, indent=1))
    if '--json' in sys.argv: Path(sys.argv[sys.argv.index('--json') + 1]).write_text(json.dumps(res, indent=1))
    return 0 if res['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
