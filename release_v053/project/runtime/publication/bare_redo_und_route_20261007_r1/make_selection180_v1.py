"""Build selection180.json for the UND route (2026-10-07, build-und): the SAME 180 val identities as the E7 understanding
programme, in manifest order: val-36 (bare_e7_understanding36_20260918_r3/selection36.json order: sha256(20260915:scene_id)
scene order) then E7X-144 (bare_e7x_understanding144_20260929_r1/selection144.json order).  Entries are copied verbatim
(+ a 'subset' tag) after these checks against the official val content: episode_index -> episode_id / object_category
match, identity_sha256 == the runner's episode_identity(split=val, ...), no duplicate identity, 36 scenes, val-36 has one
episode per scene, E7X four per scene, and every entry equals the E1 selection983 entry of the same identity.
No outcome is read.  Usage: python make_selection180_v1.py [--check-only]"""
import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

P = Path(__file__).resolve().parent
R = P.parents[1]
SRC36 = R / 'publication/bare_e7_understanding36_20260918_r3/selection36.json'
SRC144 = R / 'publication/bare_e7x_understanding144_20260929_r1/selection144.json'
E1SEL = R / 'publication/bare_e1_full983_20260918_r1/selection983.json'
CONTENT = R / 'objectnav_hm3d_v2/data/datasets/objectnav_hm3d_v2/val/content'


def canonical_sha(payload):
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def episode_identity(*, split, scene_id, episode_index, episode):
    """= runner episode_identity (scripts/run_mtu3d_objectnav_ab.py)."""
    return canonical_sha({"dataset": "HM3D ObjectNav-v2", "split": split, "scene_id": scene_id, "episode_index": int(episode_index),
                          "episode_id": str(episode.get("episode_id", episode_index)), "object_category": str(episode["object_category"])})


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def build():
    s36 = json.loads(SRC36.read_text()); s144 = json.loads(SRC144.read_text())
    e1 = {e['identity_sha256']: e for e in json.loads(E1SEL.read_text())['episodes']}
    eps = [dict(e, subset='val36') for e in s36['episodes']] + [dict(e, subset='e7x') for e in s144['episodes']]
    assert len(s36['episodes']) == 36 and len(s144['episodes']) == 144
    ids = [e['identity_sha256'] for e in eps]
    assert len(set(ids)) == 180, 'duplicate identity'
    cache = {}
    for e in eps:
        cp = Path(e['content_path'])
        assert cp.parent == CONTENT and cp.name == f"{e['scene_id']}.json.gz", cp
        if cp not in cache:
            cache[cp] = json.loads(gzip.open(cp, 'rt').read())
        ep = cache[cp]['episodes'][int(e['episode_index'])]
        assert str(ep['episode_id']) == str(e['episode_id']) and ep['object_category'] == e['object_category'], e['identity_sha256'][:12]
        assert episode_identity(split='val', scene_id=e['scene_id'], episode_index=e['episode_index'], episode=ep) == e['identity_sha256'], e['identity_sha256'][:12]
        base = {k: v for k, v in e.items() if k not in ('subset', 'reused_previous_understanding_identity')}
        ref = {k: v for k, v in e1[e['identity_sha256']].items() if k in base}
        assert base == ref, ('entry differs from the E1 selection983 entry', e['identity_sha256'][:12])
    by36 = {}
    for e in s36['episodes']:
        by36[e['scene_id']] = by36.get(e['scene_id'], 0) + 1
    by144 = {}
    for e in s144['episodes']:
        by144[e['scene_id']] = by144.get(e['scene_id'], 0) + 1
    assert len(by36) == 36 and set(by36.values()) == {1} and len(by144) == 36 and set(by144.values()) == {4} and set(by36) == set(by144)
    payload = dict(
        schema='nav3r-und-route-selection/v1', split='val', uses_outcomes=False,
        order='manifest: val-36 (selection36 order) then E7X-144 (selection144 order); chunks of 4 in this order, no reshuffle',
        scene_order=s36.get('scene_order'), episode_order=s144.get('episode_order'),
        source_files={str(SRC36): sha(SRC36), str(SRC144): sha(SRC144), str(E1SEL): sha(E1SEL)},
        subsets=dict(val36=36, e7x=144), primary_endpoint_subset='e7x',
        exclusions=[], episodes=eps)
    payload['selection_sha256'] = canonical_sha({k: v for k, v in payload.items() if k != 'selection_sha256'})
    return payload


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--check-only', action='store_true'); a = ap.parse_args()
    payload = build()
    out = P / 'selection180.json'
    if a.check_only:
        print(json.dumps(dict(episodes=len(payload['episodes']), selection_sha256=payload['selection_sha256'],
                              matches_existing=(out.exists() and json.loads(out.read_text())['selection_sha256'] == payload['selection_sha256']))))
        sys.exit(0)
    if out.exists():
        raise SystemExit(f'refusing to overwrite {out}')
    out.write_text(json.dumps(payload, indent=1, ensure_ascii=False))
    print(json.dumps(dict(written=str(out), episodes=len(payload['episodes']), selection_sha256=payload['selection_sha256'], sha256=sha(out))))
