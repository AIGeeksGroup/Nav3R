"""Lead supervisor v2 for bare_active_und_abl_conf360_20261019_r1 (2026-10-21; supersedes v1: also auto-resumes zero-decision CUDA OOM at
worker start, seen on abl_raw chunk_135_r1 when another user filled GPU 4).
When the controller has ended 'blocked' and EVERY recorded failure is a zero-decision worker-init failure ("worker exited before
ready", no decisions, no records), resume the controller (max MAX_RESUMES), logging each resume to OPS_LOG_20261019.txt.
Any other failure kind, or stage complete / ready for analysis, ends the supervisor.  Never deletes or edits package files.
Usage: python3 lead_active_supervisor_20261021.py   (system python; run detached)"""
import json, os, subprocess, time
from pathlib import Path

A = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication/bare_active_und_abl_conf360_20261019_r1')
PY = '/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python'
MAX_RESUMES = 20
LOG = A / 'lead_active_supervisor_v2_20261021.log'


def say(msg):
    line = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()) + ' lead-supervisor: ' + msg
    for p in (LOG, A / 'OPS_LOG_20261019.txt'):
        with open(p, 'a') as f:
            f.write(line + '\n')


def controller_alive():
    out = subprocess.run(['ps', '-eo', 'args'], capture_output=True, text=True).stdout
    return any('setup_and_run_und_abl.py' in l and (' run ' in l + ' ' or ' resume ' in l + ' ') and 'lead_active_supervisor' not in l
               for l in out.splitlines())


def init_failure(f):
    d = Path(f.get('out', ''))
    try:
        c = json.loads((d / 'completion.json').read_text())
        nav = (d / 'navigation.log').read_text(errors='replace')
    except Exception:
        return False
    return int(c.get('decisions', -1)) == 0 and ('worker exited before ready' in nav or 'CUDA out of memory' in nav)


resumes = 0
say('v2 start (max %d resumes; only zero-decision worker-init / CUDA-OOM failures are auto-resumed)' % MAX_RESUMES)
while True:
    time.sleep(120)
    if controller_alive():
        continue
    try:
        s = json.loads((A / 'status.json').read_text())
    except Exception as e:
        say('cannot read status.json (%r); retry' % (e,)); continue
    stage = s.get('stage', '')
    if stage != 'blocked':
        say('controller not running, stage %r -> supervisor ends' % stage); break
    fails = s.get('failures') or []
    kinds = [(f.get('arm'), f.get('tag'), init_failure(f)) for f in fails]
    if not fails or not all(k[2] for k in kinds):
        say('blocked with non-init failure(s) %s -> supervisor ends; lead must diagnose' % json.dumps(kinds)[:600]); break
    if resumes >= MAX_RESUMES:
        say('max resumes reached -> supervisor ends'); break
    resumes += 1
    say('resume #%d after init-only failures %s' % (resumes, json.dumps(kinds)[:400]))
    with open(A / ('controller_resume_sup2_%02d.log' % resumes), 'w') as lf:
        subprocess.Popen([PY, '-B', 'setup_and_run_und_abl.py', 'resume', '--caps', '4=6,6=6,7=6'], cwd=str(A), stdout=lf,
                         stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    time.sleep(180)
