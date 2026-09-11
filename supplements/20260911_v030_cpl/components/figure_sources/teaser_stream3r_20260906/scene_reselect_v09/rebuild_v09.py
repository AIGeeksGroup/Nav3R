"""Clean-output rebuild without changing inputs, source code or previous artifacts."""
from pathlib import Path
import os,subprocess,sys,hashlib,json
ROOT=Path(__file__).resolve().parent
def main():
 n=json.loads((ROOT/'style.json').read_text())['final_round'];fresh=ROOT/f'fresh_build_{n:02d}';fresh.mkdir(exist_ok=False)
 files=[ROOT/f for f in ['build_v09.py','render_views.py','style.json','selection.json','framing_hulls.npz']]
 before={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
 env=dict(os.environ);env['NAV3R_OUTPUT_ROOT']=str(fresh)
 subprocess.run([sys.executable,'-B','-X','utf8',str(ROOT/'build_v09.py'),'static','--round',str(n)],check=True,env=env)
 after={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files};assert before==after
 (fresh/'input_hashes.json').write_text(json.dumps(before,indent=2))
if __name__=='__main__':main()
