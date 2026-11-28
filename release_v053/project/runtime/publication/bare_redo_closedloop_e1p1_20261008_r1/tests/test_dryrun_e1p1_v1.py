"""Dry-run / static tests of the E1+P1 package (no simulator, no GPU).  Run AFTER setup.  Worker python (torch for --deep).
  1. byte-identical copies == the main package's files and the pinned sha256;  2. every .py compiles; components (production and
  placeholder) load (deep), derived arms == package_config, component map == package_config;  3. runner entry dry run with C0
  (repr embedding, compiles; patched text kept in tests/dryrun/);  4. worker dry run: all anchors exactly once (asserted by the
  worker), compiles, contains the P1 / M5 / persistence code and NO identity-head code;  5. grep: no identity-head path / value,
  no M1/M2 / theta_D / old theta_q value in any authored file;  6. scheduler env (no teacher, C0, bfix, component map, no stop
  flags, split val), GPU 5 refused, config written by this scheduler.
Usage: tests/test_dryrun_e1p1_v1.py [--json tests/dryrun_result_e1p1_v1.json]"""
import json, os, subprocess, sys
from pathlib import Path

sys.dont_write_bytecode = True
T = Path(__file__).resolve().parent; P = T.parent
sys.path.insert(0, str(P))
import components_e1p1_v1 as CV  # noqa: E402
import run_redo_closedloop_e1p1_v1 as S  # noqa: E402

DRIVER_PY = S.R / 'physbench_envs/envs/physbench-objectnav-habitat39/bin/python'
AUTHORED = ['components_e1p1_v1.py', 'e1p1_worker_entry_v1.py', 'run_redo_closedloop_e1p1_v1.py', 'redo_closedloop_validate_e1p1_v1.py',
            'redo_closedloop_compare_e1p1_v1.py', 'tests/test_dryrun_e1p1_v1.py']
FORBIDDEN = ['f3_head_infer', 'F3Head', 'f4_head_patch', 'best_head.pt', 's_q_mlp', 'decision_override_theta=', 'theta_D', '2.837299108505249', '2.452245521545417',
             '--object-stop-min-logit', '--object-confirmation-min-logit', 'proposer.persist == 1', "'theta_q': 0.3", '"theta_q": 0.3']
ALLOW_IN = {'tests/test_dryrun_e1p1_v1.py': FORBIDDEN, 'components_e1p1_v1.py': ['theta_D']}  # components: asserts theta_D is ABSENT


def main():
    res = dict(ok=True, checks={})
    c = json.loads((P / 'package_config.json').read_text())

    def check(name, cond, info=None):
        res['checks'][name] = dict(ok=bool(cond), info=info); res['ok'] &= bool(cond)
    for f, h in S.IDENTICAL.items():
        check(f'identical:{f}', CV.sha_file(P / f) == h == CV.sha_file(S.MAIN / f), h[:12])
    for f in AUTHORED:
        try:
            compile((P / f).read_text(), f, 'exec'); check(f'compile:{f}', True)
        except SyntaxError as e:
            check(f'compile:{f}', False, str(e))
    comp = CV.load(c['components']['file'], deep=True)
    check('components:derive_arms==package_config', CV.derive_arms(comp) == c['arms'])
    check('components:maps==package_config', all(CV.component_map(comp, a, s, c['code_sha256']) == c['component_maps'][a] for a, s in c['arms'].items()))
    for f in ('components_e1p1.json', 'components_e1p1_PLACEHOLDER.json'):
        try:
            x = CV.load(P / f, deep=True); check(f'components_load:{f}', True, dict(status=x['status'], theta_q=x['p1']['theta_q_e1p1']['value'], persist=x['p1']['persist']['value']))
        except CV.ComponentError as e:
            check(f'components_load:{f}', False, str(e))
    out = T / 'dryrun'; out.mkdir(exist_ok=True)
    base_env = {k: v for k, v in os.environ.items() if not k.startswith(('NAV3R_', 'OBJECTNAV_'))}
    base_env.update(PYTHONDONTWRITEBYTECODE='1', NAV3R_NAVFIX_AUDIT_PATH='/dev/shm/nav3r_e1p1_dryrun_navmesh.jsonl', NAV3R_DEPTHSPIN_AUDIT_PATH='/dev/shm/nav3r_e1p1_dryrun_depth.jsonl',
                    NAV3R_NAVFIX_REQUEST_ROOT='/dev/shm/nav3r_e1p1_dryrun_req', NAV3R_BFIX='a+b')
    dst = out / 'patched_runner_C0.py'
    env = dict(base_env, NAV3R_CONFIRM_RULE=json.dumps(c['redo']['confirm_rule'], sort_keys=True), NAV3R_COMPONENT_SHAS=json.dumps(c['component_maps']['e1p1'], sort_keys=True),
               NAV3R_DEPTHSPIN_DRYRUN=str(dst))
    p = subprocess.run([str(DRIVER_PY), str(P / 'redo_runner_entry_v1.py')], env=env, capture_output=True, text=True)
    check('runner_dryrun:C0', p.returncode == 0 and "NAV3R_CONFIRM = {'name': 'C0'}" in dst.read_text(), (p.stdout + p.stderr).strip().splitlines()[-1:])
    spec = c['arms']['e1p1']; dst = out / 'patched_worker_e1p1.py'
    env = dict(base_env, NAV3R_BARE_ARM='e1p1', NAV3R_BARE_ARM_SPEC=json.dumps(spec, sort_keys=True), NAV3R_REDO_DRYRUN=str(dst))
    p = subprocess.run([str(S.WORKER_PY), str(P / spec['worker_entry'])], env=env, capture_output=True, text=True)
    t = dst.read_text() if dst.exists() else ''
    need = ['insert_winner(output, p1_winner, p1_n_real)', 'mh_protect_update(cumulative.points', 'NAV3R_MH = ', 'proposer.persist == int(bare_spec["p1"]["persist"])',
            'nav3r-e1p1-point-proposal-nav-audit/v1', 'details["gate_ground_logits"] = last_gate']
    banned = ['F3Head', 'f3_head', 'decision_override_theta=bare_spec', 'f4_head_patch']
    check('worker_dryrun:e1p1', p.returncode == 0 and 'compiled' in p.stdout and all(x in t for x in need) and not any(x in t for x in banned),
          dict(tail=(p.stdout + p.stderr).strip().splitlines()[-1:], missing=[x for x in need if x not in t], banned_present=[x for x in banned if x in t]))
    hits = {}
    for f in AUTHORED:
        txt = (P / f).read_text(); allow = ALLOW_IN.get(f, [])
        h = [pat for pat in FORBIDDEN if pat not in allow and pat in txt]
        if h: hits[f] = h
    check('grep:no_head_or_m1m2_paths_values', not hits, hits)
    out_, env, text, prov, flags = S.config('e1p1', 4, 'dryrun_e1p1')
    check('scheduler:env', 'NAV3R_TEACHER_PATH' not in env and json.loads(env['NAV3R_CONFIRM_RULE']) == {'name': 'C0'} and env['NAV3R_BFIX'] == 'a+b'
          and json.loads(env['NAV3R_COMPONENT_SHAS']) == c['component_maps']['e1p1'] and flags == [] and env['OBJECTNAV_V26_EVAL_SPLIT'] == 'val'
          and '--object-stop' not in text)
    try:
        S.config('e1p1', 5, 'dryrun_gpu5'); check('scheduler:gpu5_refused', False)
    except AssertionError:
        check('scheduler:gpu5_refused', True)
    check('scheduler:config_written_by_this_scheduler', c.get('scheduler') == 'run_redo_closedloop_e1p1_v1.py', c.get('scheduler'))
    check('setup:analysis_pinned', all(CV.sha_file(P / f) == h for f, h in c['analysis_sha256'].items()), sorted(c['analysis_sha256']))
    print(json.dumps(res, indent=1))
    if '--json' in sys.argv: Path(sys.argv[sys.argv.index('--json') + 1]).write_text(json.dumps(res, indent=1))
    return 0 if res['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
