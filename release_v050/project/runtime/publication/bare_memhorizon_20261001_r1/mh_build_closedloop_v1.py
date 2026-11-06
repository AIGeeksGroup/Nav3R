"""Build a NEW P3 + memory-policy closed-loop package (PREREG_MEMHORIZON_ZH.md, after TA selection and the in-loop validation
capture): copy of bare_p3_memfix_closedloop_<src> (P3 deployed: identity head + rule D + M1/M2 + P1) whose worker entry
additionally applies mh_policy_patch.apply(text, arm['memory_policy']) (+ the protect hook right after the P1 proposal).
Nothing else changes (same stop flags, head, P1 checkpoints / thresholds, recon fix, PTv3 preprocessing except max_points
= policy capacity).  Usage: mh_build_closedloop_v1.py <policy> <half: half1|half0> <out_dir_name> [caps e.g. 0,0,3,5]
"""
import hashlib, json, shutil, subprocess, sys
from pathlib import Path

R = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime')
P = R / 'publication'
A = P / 'bare_memhorizon_20261001_r1'
SRC = {'half1': P / 'bare_p3_memfix_closedloop_20260921_r1', 'half0': P / 'bare_p3_memfix_closedloop_half0_20260921_r1'}
sys.path.insert(0, str(A))
import mh_policy_patch  # noqa: E402


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    pol, half, name = sys.argv[1], sys.argv[2], sys.argv[3]; caps = sys.argv[4] if len(sys.argv) > 4 else '0,0,3,5'
    src = SRC[half]; out = P / name; assert not out.exists(), out
    out.mkdir(); (out / 'logs').mkdir()
    for f in ('run_p1.py', 'p1_proposals.py', 'f3_head_infer.py', 'f3_worker_entry_bare.py', 'writeoff_control.py', 'status_line.py', 'analyze_p1_panel_v1.py'):
        if (src / f).exists():
            shutil.copy2(src / f, out / f)
    shutil.copy2(A / 'mh_policy_patch.py', out / 'mh_policy_patch.py')
    entry = (src / 'p1_worker_entry.py').read_text()
    old = 'text = source.read_text()\n'
    new = ('text = source.read_text()\n'
           'assert hashlib.sha256((P / "mh_policy_patch.py").read_bytes()).hexdigest() == CFG["mh_policy_patch_sha256"]\n'
           'import mh_policy_patch\n'
           'text = mh_policy_patch.apply(text, SPEC["memory_policy"])  # memory-horizon policy (PREREG_MEMHORIZON_ZH.md)\n')
    assert entry.count(old) == 1; entry = entry.replace(old, new)
    old = ('        else:\n'
           '            p1_audit = dict(schema="nav3r-p1-point-proposal-audit/v1", reason="no_point_cache" if proposer is not None else "proposer_disabled", n_proposals=0, winner=None)\n')
    assert entry.count(old) == 1; entry = entry.replace(old, old + mh_policy_patch.protect_hook_code('proposer'))
    entry = entry.replace('"""P1 closed-loop worker wrapper:', '"""P3 + MEMORY-HORIZON POLICY closed-loop worker wrapper (PREREG_MEMHORIZON_ZH.md): the P3 entry below plus\nmh_policy_patch.apply(text, arm["memory_policy"]) and, for protect policies, the protected-set update right after P1.\nOriginal: P1 closed-loop worker wrapper:', 1)
    (out / 'p1_worker_entry.py').write_text(entry); compile(entry, 'p1_worker_entry.py', 'exec')
    base = json.loads((src / 'arms_p3.json').read_text())['p3_q_dec']
    arm = dict(base, memory_policy=dict(mh_policy_patch.POLICY_SPECS[pol], name=pol),
               description=f"P3 (p3_q_dec) + memory-horizon policy {pol} {json.dumps(mh_policy_patch.POLICY_SPECS[pol])} (PREREG_MEMHORIZON_ZH.md)")
    arms = {f'p3mh_{pol}': arm}; (out / 'arms_p3mh.json').write_text(json.dumps(arms, indent=1))
    src_cfg = json.loads((src / 'package_config.json').read_text())
    subprocess.check_call([sys.executable, str(out / 'run_p1.py'), 'setup', '--arms-json', str(out / 'arms_p3mh.json'), '--caps', caps,
                           '--selection-file', src_cfg['selection_file'], '--split', src_cfg['split'], '--code-root', src_cfg['code_root'], '--half', half], cwd=str(out), stdout=subprocess.DEVNULL)
    c = json.loads((out / 'package_config.json').read_text())
    c['mh_policy_patch_sha256'] = sha(out / 'mh_policy_patch.py'); c4, c5, c6, c7 = [int(x) for x in caps.split(',')]
    c['max_point_jobs_per_gpu'] = {'4': c4, '5': c5, '6': c6, '7': c7}; c['baseline_package'] = str(src)
    (out / 'package_config.json').write_text(json.dumps(c, indent=2))
    print(json.dumps(dict(package=str(out), arm=list(arms), panel=c['panel'].get('half'), n=c['panel'].get('n'), caps=c['max_point_jobs_per_gpu'], memory_policy=arm['memory_policy'])))


if __name__ == '__main__':
    main()
