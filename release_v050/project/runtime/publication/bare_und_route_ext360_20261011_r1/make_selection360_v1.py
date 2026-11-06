"""EXT360 selection (prereg und_ext_prereg_20261011/PREREG_UND_FIXEDSTATE_EXT360_ZH.md s.3; 2026-10-11).

build_selection() = make_e7x_package.build_selection (bare_paper_metrics_20260929_r1/make_e7x_package.py:29-54) with the
source set, the per-scene count and the seed as parameters.  EXT360 arguments: source = selection1000.json minus the 180
identities of selection180.json; 10 per scene; random.Random(20261011); per-scene category round-robin, each category pool
sorted by identity then shuffled; final order by sha256("20260915:"+scene_id), then sha256("20260915:"+identity).
Identity information only - no outcome file is read.
Self-test: the same function with the E7X arguments (selection983 minus selection36, 4 per scene, seed 20260929) must
reproduce bare_e7x_understanding144_20260929_r1/selection144.json exactly.
Checks (as make_selection180_v1.py): content_path = official val content, episode_id / object_category match the official
episode, identity_sha256 == runner episode_identity(split=val), every entry == the selection1000 entry (kept keys), no
overlap with the 180, 36 scenes x 10, no duplicate.
Modes:  (default) write selection360.json (+ build/selection_manifest.json)
        --smoke-old  write selection_smoke_old.json: 4 ORIGINAL identities (selection180 indices 84-87 = original
                     und_route_chunk0084, entries verbatim) for the engineering smoke only; never part of the endpoint
        --check-only rebuild and compare with the existing file(s)
Refuses to overwrite."""
import argparse
import collections
import gzip
import hashlib
import json
import random
import sys
import time
from pathlib import Path

P = Path(__file__).resolve().parent
R = P.parents[1]
PUB = R / 'publication'
SEL1000 = PUB / 'bare_navfix_rerun_20261005_r1/selection1000.json'
SEL180 = PUB / 'bare_redo_und_route_20261007_r1/selection180.json'
SEL983 = PUB / 'bare_e1_full983_20260918_r1/selection983.json'
SEL36 = PUB / 'bare_e7_understanding36_20260918_r3/selection36.json'
SEL144 = PUB / 'bare_e7x_understanding144_20260929_r1/selection144.json'
E7X_GEN = PUB / 'bare_paper_metrics_20260929_r1/make_e7x_package.py'
PREREG = P / 'prereg/PREREG_UND_FIXEDSTATE_EXT360_ZH.md'
PREREG_SHA = '9e30fa8a084b17e86a3862542b529664043a1b6c9c4c40543cfd69eaa7258689'
CONTENT = R / 'objectnav_hm3d_v2/data/datasets/objectnav_hm3d_v2/val/content'
KEEP = ('identity_sha256', 'scene_id', 'episode_index', 'episode_id', 'object_category', 'content_path')
PER_SCENE = 10
SEED = 20261011
SUBSET = 'ext360'
SMOKE_INDICES = (84, 85, 86, 87)
OUT = P / 'selection360.json'
SMOKE_OUT = P / 'selection_smoke_old.json'
MANIFEST = P / 'build/selection_manifest.json'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def canonical_sha(payload):
    body = {k: v for k, v in payload.items() if k != 'selection_sha256'}
    return hashlib.sha256(json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest()


def key(s):
    return hashlib.sha256(('20260915:' + s).encode()).hexdigest()


def episode_identity(*, split, scene_id, episode_index, episode):
    """= runner episode_identity (scripts/run_mtu3d_objectnav_ab.py), as in make_selection180_v1.py."""
    payload = {"dataset": "HM3D ObjectNav-v2", "split": split, "scene_id": scene_id, "episode_index": int(episode_index),
               "episode_id": str(episode.get("episode_id", episode_index)), "object_category": str(episode["object_category"])}
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def build_selection(source_eps, excluded_ids, per_scene, seed):
    """VERBATIM logic of make_e7x_package.build_selection lines 31-48 (source / exclusions / count / seed as arguments)."""
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for e in source_eps:
        if e['identity_sha256'] not in excluded_ids:
            by[e['scene_id']][e['object_category']].append(e)
    rng = random.Random(seed); chosen = []
    for sc in sorted(by):
        cats = sorted(by[sc]); rng.shuffle(cats)
        pools = {c: sorted(by[sc][c], key=lambda e: e['identity_sha256']) for c in cats}
        for c in cats:
            rng.shuffle(pools[c])
        pick = []
        while len(pick) < per_scene and any(pools.values()):
            for c in cats:
                if pools[c] and len(pick) < per_scene:
                    pick.append(pools[c].pop())
        assert len(pick) == per_scene, sc
        chosen += pick
    chosen.sort(key=lambda e: (key(e['scene_id']), key(e['identity_sha256'])))
    return [dict({k: e[k] for k in KEEP}, reused_previous_understanding_identity=False) for e in chosen]


def self_test_e7x():
    s983 = json.loads(SEL983.read_text())['episodes']; s36 = {e['identity_sha256'] for e in json.loads(SEL36.read_text())['episodes']}
    got = build_selection(s983, s36, 4, 20260929)
    want = json.loads(SEL144.read_text())['episodes']
    assert got == want, 'E7X port does not reproduce selection144.json'
    return dict(reproduced=str(SEL144), episodes=len(got), equal=True)


def check_entries(eps, ref_by_id):
    cache = {}
    for e in eps:
        cp = Path(e['content_path'])
        assert cp.parent == CONTENT and cp.name == f"{e['scene_id']}.json.gz", cp
        if cp not in cache:
            cache[cp] = json.loads(gzip.open(cp, 'rt').read())
        ep = cache[cp]['episodes'][int(e['episode_index'])]
        assert str(ep['episode_id']) == str(e['episode_id']) and ep['object_category'] == e['object_category'], e['identity_sha256'][:12]
        assert episode_identity(split='val', scene_id=e['scene_id'], episode_index=e['episode_index'], episode=ep) == e['identity_sha256'], e['identity_sha256'][:12]
        ref = ref_by_id[e['identity_sha256']]
        assert {k: e[k] for k in KEEP} == {k: ref[k] for k in KEEP}, ('entry differs from its source entry', e['identity_sha256'][:12])


def build_main():
    s1000 = json.loads(SEL1000.read_text()); s180 = json.loads(SEL180.read_text())
    assert len(s1000['episodes']) == 1000 and len(s180['episodes']) == 180
    ex = {e['identity_sha256'] for e in s180['episodes']}
    by1000 = {e['identity_sha256']: e for e in s1000['episodes']}
    assert len(by1000) == 1000 and ex <= set(by1000), 'selection180 must be a subset of selection1000'
    eps = [dict(e, subset=SUBSET) for e in build_selection(s1000['episodes'], ex, PER_SCENE, SEED)]
    ids = [e['identity_sha256'] for e in eps]
    assert len(eps) == 360 and len(set(ids)) == 360, 'duplicate identity'
    assert not (set(ids) & ex), 'overlap with the original 180'
    per_scene = collections.Counter(e['scene_id'] for e in eps)
    assert len(per_scene) == 36 and set(per_scene.values()) == {PER_SCENE}
    assert set(per_scene) == {e['scene_id'] for e in s180['episodes']}
    check_entries(eps, by1000)
    assert sha(PREREG) == PREREG_SHA
    payload = dict(
        schema='nav3r-und-route-selection/v1-ext360', split='val', uses_outcomes=False,
        order='manifest: scenes by sha256(20260915:scene_id), episodes by sha256(20260915:identity) within scene; chunks of 4 in this order, no reshuffle',
        scene_order='sha256(20260915:scene_id)', episode_order='sha256(20260915:canonical_identity) within scene',
        selection_mode='EXT360: 10 per val scene, category round-robin (E7X rule, make_e7x_package.py:29-54), seed 20261011',
        seed=SEED, per_scene=PER_SCENE,
        source_files={str(SEL1000): sha(SEL1000), str(SEL180): sha(SEL180), str(E7X_GEN): sha(E7X_GEN)},
        prereg={str(PREREG): PREREG_SHA}, exclusions=sorted(ex), subsets={SUBSET: 360}, primary_endpoint_subset=SUBSET, episodes=eps)
    payload['selection_sha256'] = canonical_sha(payload)
    stats = dict(per_scene=dict(sorted(per_scene.items())), per_category=dict(sorted(collections.Counter(e['object_category'] for e in eps).items())),
                 per_scene_category={s: dict(sorted(collections.Counter(e['object_category'] for e in eps if e['scene_id'] == s).items())) for s in sorted(per_scene)},
                 remaining_pool=len(by1000) - len(ex), overlap_with_180=0, from_17_not_in_983=sum(not by1000[i].get('in_selection983', True) for i in ids))
    return payload, stats


def build_smoke():
    s180 = json.loads(SEL180.read_text())
    eps = [s180['episodes'][i] for i in SMOKE_INDICES]
    s1000 = {e['identity_sha256']: e for e in json.loads(SEL1000.read_text())['episodes']}
    check_entries(eps, s1000)
    payload = dict(schema='nav3r-und-route-selection-smoke/v1', split='val', uses_outcomes=False,
                   purpose='EXT360 engineering smoke of the copied route package on 4 ORIGINAL identities (selection180 indices 84-87 = original run '
                           'und_route_chunk0084_g6); compared with the original outputs; never part of any endpoint',
                   source_files={str(SEL180): sha(SEL180)}, source_indices=list(SMOKE_INDICES), episodes=eps)
    payload['selection_sha256'] = canonical_sha(payload)
    return payload


def write(path, payload):
    if path.exists():
        raise SystemExit(f'refusing to overwrite {path}')
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False))


def update_manifest(name, path, payload, extra):
    man = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else dict(schema='nav3r-und-route-ext360-selection-manifest/v1', files={})
    assert name not in man['files'], name
    man['files'][name] = dict(path=str(path), sha256=sha(path), selection_sha256=payload['selection_sha256'], episodes=len(payload['episodes']),
                              written=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), generator=str(Path(__file__).resolve()), generator_sha256=sha(__file__), **extra)
    t = MANIFEST.with_suffix('.tmp'); t.write_text(json.dumps(man, indent=1)); t.replace(MANIFEST)


if __name__ == '__main__':
    sys.dont_write_bytecode = True
    ap = argparse.ArgumentParser(); ap.add_argument('--smoke-old', action='store_true'); ap.add_argument('--check-only', action='store_true'); a = ap.parse_args()
    st = self_test_e7x()
    if a.smoke_old:
        payload = build_smoke()
        if a.check_only:
            print(json.dumps(dict(matches_existing=SMOKE_OUT.exists() and json.loads(SMOKE_OUT.read_text())['selection_sha256'] == payload['selection_sha256']))); sys.exit(0)
        write(SMOKE_OUT, payload); update_manifest(SMOKE_OUT.name, SMOKE_OUT, payload, dict(kind='smoke_old', e7x_self_test=st))
        print(json.dumps(dict(written=str(SMOKE_OUT), episodes=len(payload['episodes']), selection_sha256=payload['selection_sha256'], sha256=sha(SMOKE_OUT),
                              identities=[e['identity_sha256'][:12] for e in payload['episodes']]), indent=1)); sys.exit(0)
    payload, stats = build_main()
    if a.check_only:
        print(json.dumps(dict(e7x_self_test=st, selection_sha256=payload['selection_sha256'],
                              matches_existing=OUT.exists() and json.loads(OUT.read_text())['selection_sha256'] == payload['selection_sha256']))); sys.exit(0)
    write(OUT, payload); update_manifest(OUT.name, OUT, payload, dict(kind='ext360', e7x_self_test=st, stats=stats))
    print(json.dumps(dict(written=str(OUT), episodes=len(payload['episodes']), selection_sha256=payload['selection_sha256'], sha256=sha(OUT), e7x_self_test=st, **stats), indent=1))
