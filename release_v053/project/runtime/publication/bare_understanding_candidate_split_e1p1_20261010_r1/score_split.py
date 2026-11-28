"""Pinned unchanged metrics; only select same-run legacy vs split boxes/readout."""
import argparse,hashlib,importlib.util,json,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'bare_understanding_aabb_fix_e1p1_20261009_r1/paired_scoring_r2/score_same_run_v2.py'
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--arm',choices=['legacy','split'],required=True);a=ap.parse_args()
    freeze=json.loads((HERE/'same_run_freeze.json').read_text())
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()==freeze['scorer_source_sha256']
    spec=importlib.util.spec_from_file_location('fixed_metrics_score',SOURCE);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    m.HERE=HERE;oldread=m.readrows
    def read(p):
        rows=oldread(p)
        if a.arm=='legacy' and p.name=='deployment_shard00.jsonl':
            for r in rows:
                r=dict(r)
                r['winner']=r['legacy_bbox_winner'];r['bbox_winner']=r['legacy_bbox_winner']
                r['readout_point_selected']=r['legacy_readout_point_selected']
                yield r
        else:yield from rows
    m.readrows=lambda p:list(read(p))
    # Historical scorer names: mean=legacy STANDARD AABB, bbox=new split AABB.
    sys.argv=[str(SOURCE),'--geometry','mean' if a.arm=='legacy' else 'bbox'];m.main()
if __name__=='__main__':main()
