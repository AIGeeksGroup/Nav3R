"""build-p1 TEST ONLY: synthetic label-v2 rows (v1 labels_*.jsonl format) for the decisions of a stream-rows dir, so that the
calibration / theta_q code paths can run before GT/label v2 exist.  positives = the real candidate with the highest frozen
logit on even decisions, none on odd ones.  NEVER use for fitting anything that is kept."""
import glob, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import p1v2_common as C  # noqa: E402

rows_dir, out_dir = sys.argv[1], Path(sys.argv[2]); (out_dir / 'shard_00').mkdir(parents=True, exist_ok=True)
recs, _ = C.load_records(sorted(glob.glob(str(C.CAP / 'runs/cap_train_chunk*'))))
with open(out_dir / 'shard_00/labels_00.jsonl', 'w') as fh:
    for f in glob.glob(rows_dir + '/decisions_shard*.jsonl'):
        for l in open(f):
            x = json.loads(l)
            if x.get('episode_done') or not x.get('has_cloud') or 'real_idx' not in x: continue
            pos = [x['real_idx'][max(range(len(x['real_logits'])), key=lambda i: x['real_logits'][i])]] if (x['decision'] % 2 == 0 and x['real_idx']) else []
            fh.write(json.dumps(dict(identity=x['identity'], decision_index=x['decision'], step=recs[x['identity']]['decision_trace'][x['decision']]['step'], positives=pos, label_source='SYNTHETIC_STUB')) + '\n')
print('stub labels written', out_dir)
