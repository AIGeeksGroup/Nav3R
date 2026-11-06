"""run the production audit assertions of run_redo_capture_v1.py on a trial capture's audit files.  Usage: audit_capture.py RUN_DIR ..."""
import importlib.util, sys
from pathlib import Path
sys.dont_write_bytecode = True
PKG = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication/bare_redo_train_capture_20261007_r1')
sys.path.insert(0, str(PKG))
spec = importlib.util.spec_from_file_location('sched', PKG / 'run_redo_capture_v1.py')
S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
c = S.cfg(); exp = c['navfix_expected_fp']
for d in sys.argv[1:]:
    for name in ('navfix_navmesh_audit.jsonl', 'actual_execution_audit.jsonl', 'depthspin_depth_audit.jsonl'):
        f = Path(d) / name
        print(Path(d).name, name, 'rows asserted ok', S._audit_file(f, c, exp) if f.exists() else 'FILE MISSING')
