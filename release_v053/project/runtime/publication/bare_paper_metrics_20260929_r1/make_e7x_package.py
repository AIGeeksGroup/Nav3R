"""E7X (PREREG_E7X_ZH.md): generate the NEW package publication/bare_e7x_understanding144_20260929_r1 -- the E7 bare-route
understanding package re-instantiated on 144 NEW val episodes (4 per val scene, category-balanced, seed 20260929, from the
983-episode val panel minus the 36 E7 identities).  The original generator (staging/bare_frame_20260918/code/scripts/
make_bare_e7_package.py) is IMPORTED READ-ONLY for its config builder, README and pinned-snapshot logic; its templates are
copied verbatim except preflight.py, where exactly five string replacements (each asserted to match once) swap the pinned
selection hash and the 36-episode counts for this manifest.  Nothing under staging/ is modified.  Nothing is launched.
Usage: make_e7x_package.py [--dry-run]
"""
import argparse, collections, hashlib, json, os, random, sys, time
from pathlib import Path
from types import SimpleNamespace

R = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime')
S = R / 'staging/bare_frame_20260918/code'
sys.path.insert(0, str(S / 'scripts'))
import make_bare_e7_package as G  # noqa: E402  (read-only import)

NAME = 'bare_e7x_understanding144_20260929_r1'
SEL983 = R / 'publication/bare_e1_full983_20260918_r1/selection983.json'
E7SEL = R / 'publication/bare_e7_understanding36_20260918_r3/selection36.json'
PER_SCENE = 4; SEED = 20260929
KEEP = ('identity_sha256', 'scene_id', 'episode_index', 'episode_id', 'object_category', 'content_path')


def key(s):
    return hashlib.sha256(('20260915:' + s).encode()).hexdigest()


def build_selection():
    e7 = json.load(open(E7SEL))['episodes']; e7ids = {e['identity_sha256'] for e in e7}
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for e in json.load(open(SEL983))['episodes']:
        if e['identity_sha256'] not in e7ids:
            by[e['scene_id']][e['object_category']].append(e)
    rng = random.Random(SEED); chosen = []
    for sc in sorted(by):
        cats = sorted(by[sc]); rng.shuffle(cats)
        pools = {c: sorted(by[sc][c], key=lambda e: e['identity_sha256']) for c in cats}
        for c in cats:
            rng.shuffle(pools[c])
        pick = []
        while len(pick) < PER_SCENE and any(pools.values()):
            for c in cats:
                if pools[c] and len(pick) < PER_SCENE:
                    pick.append(pools[c].pop())
        assert len(pick) == PER_SCENE, sc
        chosen += pick
    chosen.sort(key=lambda e: (key(e['scene_id']), key(e['identity_sha256'])))
    eps = [dict({k: e[k] for k in KEEP}, reused_previous_understanding_identity=False) for e in chosen]
    payload = dict(episodes=eps, scene_order='sha256(20260915:scene_id)', episode_order='sha256(20260915:canonical_identity) within scene',
                   uses_outcomes=False, source_files=[str(SEL983)], exclusions=sorted(e7ids), selection_mode='E7X: 4 per val scene, category round-robin, seed 20260929',
                   seed=SEED, per_scene=PER_SCENE)
    payload['selection_sha256'] = G.canonical_selection_sha256(payload)
    return payload


def patched_preflight(new_sha):
    t = (G.TEMPLATES / 'preflight.py').read_text()
    edits = [('SELECTION_CANONICAL_SHA256 = "%s"' % G.SELECTION_CANONICAL_SHA256, 'SELECTION_CANONICAL_SHA256 = "%s"  # E7X manifest' % new_sha),
             ('        self.assertEqual(len(eps), 36)\n', '        self.assertEqual(len(eps), 144)\n'),
             ('        self.assertEqual(len({e["identity_sha256"] for e in eps}), 36)\n', '        self.assertEqual(len({e["identity_sha256"] for e in eps}), 144)\n'),
             ('uses_outcomes=False, episodes=36, scenes=36, one_matched_episode_per_scene=True),', 'uses_outcomes=False, episodes=144, scenes=36, one_matched_episode_per_scene=False),'),
             ('schema="nav3r-bare-frame-E7-understanding36-prereg/v2"', 'schema="nav3r-bare-frame-E7X-understanding144-prereg/v1"')]
    for i, (old, new) in enumerate(edits):
        n = t.count(old)
        assert n == 1, ('preflight edit %d matched %d times' % (i, n), old[:80])
        t = t.replace(old, new)
    compile(t, 'preflight.py', 'exec')
    return t.encode()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--dry-run', action='store_true'); a = ap.parse_args()
    payload = build_selection(); sel_bytes = (json.dumps(payload, indent=1) + '\n').encode()
    args = SimpleNamespace(gpus='4,5,6,7', jobs_per_gpu=2, min_free_mib=30720, chunk_size=4, per_job_mib=16384, launch_spacing_s=180.0, max_attempts=2)
    cfg = G.build_config(args, R)
    sel_path = R / 'publication' / NAME / 'selection144.json'
    cfg.update(experiment_id='E7X', generated=time.time(), generated_by=str(Path(__file__).resolve()), selection_file='selection144.json',
               selection_source=str(sel_path), selection_file_sha256=hashlib.sha256(sel_bytes).hexdigest(),
               selection_canonical_sha256=payload['selection_sha256'], episode_count=len(payload['episodes']), scene_count=len({e['scene_id'] for e in payload['episodes']}))
    note = ('> **E7X（2026-09-29，PREREG_E7X_ZH.md）**：本包是 E7 在 144 个新 val episode 上的复刻（每个 val 场景 4 个，类别轮换，种子 20260929，'
            '来自 983 面板并排除 E7 的 36 个 identity）。模板、锁定代码与规则同 E7；下文中出现的"36 回合"指原 E7，本包为 144 回合 / 36 场景。\n\n')
    files = {'package_config.json': (json.dumps(cfg, indent=2, ensure_ascii=False) + '\n').encode(),
             'README_ZH.md': (note + G.readme(cfg, NAME)).encode(), 'selection144.json': sel_bytes}
    for f in G.TEMPLATE_FILES:
        files[f] = patched_preflight(payload['selection_sha256']) if f == 'preflight.py' else (G.TEMPLATES / f).read_bytes()
    pinned = {}
    for rel in G.SNAPSHOT_FILES:
        data = (S / rel).read_bytes()
        files['pinned/scripts/' + Path(rel).name] = data
        pinned[Path(rel).name] = dict(source=str(S / rel), sha256=hashlib.sha256(data).hexdigest(), bytes=len(data), source_mtime=os.stat(S / rel).st_mtime)
        assert pinned[Path(rel).name]['sha256'] == cfg['code_sha256'][rel]
    files['pinned/PINNED.json'] = (json.dumps(dict(schema='nav3r-bare-frame-E7-pinned-snapshot/v1', taken=time.time(), code_root=str(S), files=pinned,
                                                   note='E7X: byte copies of the staging files this package executes or imports for the replay'), indent=2) + '\n').encode()
    stats = dict(episodes=len(payload['episodes']), scenes=cfg['scene_count'], by_category=dict(collections.Counter(e['object_category'] for e in payload['episodes'])),
                 selection_sha256=payload['selection_sha256'])
    print(json.dumps(stats, indent=1))
    if a.dry_run:
        print('dry run: would create', R / 'publication' / NAME, sorted(files)); return
    dest = R / 'publication' / NAME
    dest.mkdir(parents=False, exist_ok=False); (dest / 'pinned' / 'scripts').mkdir(parents=True)
    for n, data in files.items():
        (dest / n).write_bytes(data)
    for sub in ('runs', 'smoke_runs', 'controller_logs'):
        (dest / sub).mkdir()
    assert hashlib.sha256((dest / 'selection144.json').read_bytes()).hexdigest() == cfg['selection_file_sha256']
    print('created', dest)


if __name__ == '__main__':
    main()
