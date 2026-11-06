"""GPU memory per process class (read-only): our worker entries by arm vs other users' processes."""
import subprocess, collections
uu = {l.split(',')[1].strip(): l.split(',')[0].strip() for l in subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader'], text=True).splitlines()}
rows = [l.split(',') for l in subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_memory', '--format=csv,noheader,nounits'], text=True).splitlines() if l.strip()]
out = collections.defaultdict(list)
for g, p, m in rows:
    try: args = subprocess.check_output(['ps', '-o', 'user=,args=', '-p', p.strip()], text=True)
    except subprocess.CalledProcessError: args = '?'
    cls = next((k for k in ('e1_worker_entry_navfix', 'f3_worker_entry_bare', 'p1_worker_entry') if k in args), None) or ('other:' + args.split()[0] if args.strip() else 'other:?')
    out[(uu[g.strip()], cls)].append(int(m))
for (g, c), v in sorted(out.items()):
    print(f'gpu{g} {c:34s} n={len(v)} mean={sum(v)//len(v)} max={max(v)} total={sum(v)}')
