"""build-p1 v2_1 (review-redo RISK-2): crash-safe per-episode row storage of p1_stream_rows_v2_1.py and the ONLY loader the
consumers (verifier / Platt / theta_q v2_1) may use.

Layout: <rows>/episodes/<identity>/{decisions.jsonl, clusters.jsonl, cfeat.npy, done.json}.  An episode is built in
<rows>/episodes/.tmp_<identity>/ and published by ONE atomic os.rename after done.json (written last) is closed; a crash
leaves only a .tmp_ dir, which the next run of the same shard deletes and recomputes from scratch.  Every row carries the
run_id of the attempt that wrote it; the loader refuses an episode whose rows / cfeat do not all belong to the run_id in
its done.json, whose cfeat rows are not exactly 0..n-1 of its cluster rows, or legacy v2 shard files in the same dir.
"""
import json, os, shutil, uuid
from pathlib import Path
import numpy as np

SCHEMA = 'nav3r-p1v2_1-stream-rows/v1'


def new_run_id():
    return uuid.uuid4().hex[:16]


class EpisodeWriter:
    def __init__(self, rows_dir, ident, run_id):
        self.final = Path(rows_dir) / 'episodes' / ident; self.tmp = Path(rows_dir) / 'episodes' / f'.tmp_{ident}'
        if self.final.exists():
            raise RuntimeError(f'episode already published: {self.final}')
        if self.tmp.exists():
            shutil.rmtree(self.tmp)
        self.tmp.mkdir(parents=True)
        self.run_id = run_id; self.ident = ident
        self.fd = open(self.tmp / 'decisions.jsonl', 'w'); self.fc = open(self.tmp / 'clusters.jsonl', 'w'); self.feats = []; self.n_dec = 0

    def decision(self, row):
        self.fd.write(json.dumps(dict(row, run_id=self.run_id), allow_nan=False) + '\n'); self.n_dec += 1

    def cluster(self, row, feat):
        row = dict(row, run_id=self.run_id, cfeat_row=len(self.feats)); self.feats.append(np.asarray(feat, np.float32))
        self.fc.write(json.dumps(row, allow_nan=False) + '\n')

    def publish(self, done):
        self.fd.close(); self.fc.close()
        np.save(self.tmp / 'cfeat.npy', np.stack(self.feats).astype(np.float32) if self.feats else np.zeros((0, 1088), np.float32))
        with open(self.tmp / 'done.json', 'w') as f:
            json.dump(dict(done, schema=SCHEMA, identity=self.ident, run_id=self.run_id, n_decision_rows=self.n_dec, n_cluster_rows=len(self.feats)), f, allow_nan=False)
            f.flush(); os.fsync(f.fileno())
        os.rename(self.tmp, self.final)   # atomic publish (same directory)


def clean_stale_tmp(rows_dir, identities):
    """remove .tmp_ dirs of THIS shard's identities only (another shard may be writing its own)."""
    n = 0
    for ident in identities:
        t = Path(rows_dir) / 'episodes' / f'.tmp_{ident}'
        if t.exists():
            shutil.rmtree(t); n += 1
    return n


def published(rows_dir):
    d = Path(rows_dir) / 'episodes'
    return {p.name for p in d.iterdir() if p.is_dir() and not p.name.startswith('.') and (p / 'done.json').exists()} if d.exists() else set()


def load_rows(rows_dir, require_ok=True):
    """-> dec {key: row}, eps {identity: done}, clusters [row], Xp float32 [n, 1088]; strict consistency checks."""
    d = Path(rows_dir)
    legacy = list(d.glob('decisions_shard*.jsonl')) + list(d.glob('clusters_shard*.jsonl'))
    if legacy:
        raise RuntimeError(f'legacy v2 shard files in {d} (not crash-safe): {legacy[:2]}')
    dec = {}; eps = {}; cl = []; feats = []
    for ident in sorted(published(d)):
        e = d / 'episodes' / ident; done = json.load(open(e / 'done.json'))
        if done.get('schema') != SCHEMA or done['identity'] != ident:
            raise RuntimeError(f'bad done.json {e}')
        rid = done['run_id']
        drows = [json.loads(l) for l in open(e / 'decisions.jsonl')]; crows = [json.loads(l) for l in open(e / 'clusters.jsonl')]
        F = np.load(e / 'cfeat.npy')
        if len(drows) != done['n_decision_rows'] or len(crows) != done['n_cluster_rows'] or F.shape != (len(crows), 1088):
            raise RuntimeError(f'row counts do not match done.json in {e}')
        if any(r['run_id'] != rid for r in drows + crows):
            raise RuntimeError(f'rows from another run_id in {e}')
        if [r['cfeat_row'] for r in crows] != list(range(len(crows))):
            raise RuntimeError(f'cfeat_row not 0..n-1 in {e}')
        keys = {r['key'] for r in drows}
        if len(keys) != len(drows) or any(r['identity'] != ident for r in drows + crows) or any(r['key'] not in keys for r in crows):
            raise RuntimeError(f'inconsistent keys in {e}')
        if require_ok and not done.get('ok'):
            continue
        eps[ident] = done
        for r in drows: dec[r['key']] = r
        cl.extend(crows); feats.append(F)
    Xp = np.concatenate(feats).astype(np.float32) if feats else np.zeros((0, 1088), np.float32)
    assert len(Xp) == len(cl)
    return dec, eps, cl, Xp
