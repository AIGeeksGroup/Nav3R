from pathlib import Path
import json, importlib.util, shlex
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('remote',HERE.parent/'v025_reconstruction_full_outputs_003/remote_job.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
cases=json.loads((HERE/'showcase_manifest.json').read_text())['cases']
script='import json\nCASES=json.loads('+repr(json.dumps(cases))+')\n'+(HERE/'scan_remote_candidates.py').read_text()
c=m.connect()
try:
    stdin,stdout,stderr=c.exec_command(shlex.quote(m.PYTHON)+' -B -',timeout=600)
    stdin.write(script);stdin.flush();stdin.channel.shutdown_write()
    result=stdout.read();errors=stderr.read().decode();status=stdout.channel.recv_exit_status()
    if status:raise RuntimeError(errors)
    data=json.loads(result)
    (HERE/'ranked_candidates.json').write_bytes(result)
    print(json.dumps({'scenes':data['scenes'],'candidate_states':len(data['ranked']),'top_per_scene':[
        next(r for r in data['ranked'] if r['case']==x['folder']) for x in cases]},indent=2))
finally:c.close()
