"""One-line status of the REDO closed-loop scheduler (read-only)."""
import glob, json, subprocess, time
from pathlib import Path

P = Path(__file__).resolve().parent
s = json.load(open(P / 'scheduler_status.json'))
requeued = {j['tag'] for j in s.get('jobs', []) if j.get('requeued_oom')}
fails = []
for f in glob.glob(str(P / 'runs/*_chunk*/completion.json')):
    j = json.load(open(f))
    if (j.get('exit_code') or j.get('missing_indices')) and Path(f).parent.name not in requeued:
        fails.append((Path(f).parent.name, j.get('exit_code'), len(j.get('missing_indices') or [])))
cards = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used,memory.free,utilization.gpu', '--format=csv,noheader,nounits'], text=True).split('\n')
cards = ' '.join('g%s:%s/%sfree/%s%%' % tuple(x.strip() for x in l.split(',')) for l in cards if l.strip() and l.split(',')[0].strip() in ('4', '6', '7'))
print(f"{time.strftime('%H:%M', time.gmtime())}UTC status={s['status']} done={s.get('completed')} active={s.get('active')} pending={s.get('pending')} "
      f"budget={s.get('budget_mib')} oomRQ={s.get('oom_requeued')} audit_ok={s.get('audit_rows_ok')} audit_fail={s.get('audit_failure', '')[:120]} "
      f"fails={fails[:5]} n_fail={len(fails)} upd_age={int(time.time() - s.get('updated', 0))}s | {cards}")
