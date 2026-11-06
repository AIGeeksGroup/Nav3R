"""UND-ABL CONF360 builder (2026-10-19).  Creates the derived files of bare_active_und_abl_conf360_20261019_r1 from read-only
sources with exact, asserted text replacements and writes build_manifest.json.  Never overwrites (exclusive creation).
  * active_capture_abl.py  = CONF360 active_capture.py (sha adce4bb9) with instrument() bound to the ablation proposer
    p1_proposals_abl.py (sha d36c0bec) instead of p1_proposals.py; stage/export/views/add_to_text unchanged; the same-input
    test extended to the no-gate configuration.  (Without this, the recorder would rebind the ORIGINAL propose() and silently
    restore the q > P_raw comparison in abl_nogate.)
  * score_active_ref_v1.py = active_redesign_20261012/score_active_ref_v1.py (sha b41a6771) with ONLY the output-root guard
    changed to this package.
  * selection360.json      = byte-identical copy of the CONF360 selection (sha ca48c262).
Usage (from the package directory): <habitat python> -B build_und_abl_pkg_v1.py"""
import hashlib, json, sys, time
from pathlib import Path

sys.dont_write_bytecode = True
H = Path(__file__).resolve().parent; PUB = H.parent
assert H.name == 'bare_active_und_abl_conf360_20261019_r1', H
CONF = PUB / 'bare_active_osg_conf360_20261012_r1'; RED = PUB / 'active_redesign_20261012'
SRC = {CONF / 'active_capture.py': 'adce4bb99cf65c7c82be5ebb372ad447083e8d48047aca49d5b55f57e1fffaf5',
       RED / 'score_active_ref_v1.py': 'b41a677193460b43a4d7503e94f5ef659e0720649b9eeddc6058d3493b37421d',
       CONF / 'selection360.json': 'ca48c2621fb9f2017fb12fd8deb6a3c0120c05fc6337a38d7eb671bc954a7e0a'}
P1_ORIG = '0a40ed5f75aca6f155eda17b9ef6ab27b42c0dfbcb1d1b5a5524e7242ce5a146'
P1_ABL = 'd36c0bec44ca025638148e699d3a7e888b1cc11aaac06bc10cae6937cdbe4a04'


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def replace_once(text, old, new, label):
    assert text.count(old) == 1, (label, text.count(old))
    return text.replace(old, new)


def write_new(path, text):
    with open(path, 'x') as f:
        f.write(text)


AC_DOC = '''"""Passive recorder: no semantic assets, weights, actions or inference values modified.
UND-ABL copy (2026-10-19, build_und_abl_pkg_v1.py) of bare_active_osg_conf360_20261012_r1/active_capture.py (sha adce4bb9):
instrument() recompiles propose() of the ABLATION proposer p1_proposals_abl.py (sha d36c0bec; = p1_proposals.py plus the
compare_mtu3d flag used by abl_nogate) and asserts that the instrumented object is that class.  Everything else (views, stage,
export, add_to_text, tests) is unchanged; test_same_input_proposer is extended to the no-gate configuration."""'''

AC_TAIL = '''def _fixture(mod, theta, persist, compare, platt_b):
    import torch
    class Head(torch.nn.Module):
        def forward(self, x):
            y = torch.zeros((len(x),7)); y[:,0] = 10; return y
    class Verifier(torch.nn.Module):
        def forward(self, x, xp): return torch.full((len(x),), 3.)
    obj = mod.PointProposer.__new__(mod.PointProposer)
    obj.calls=0; obj.device='cpu'; obj.head=Head(); obj.verifier=Verifier(); obj.use_pt=False
    obj.mu=np.zeros(22,np.float32); obj.sd=np.ones(22,np.float32)
    obj.minpts=30; obj.tau=.5; obj.max_proposals=16; obj.theta_q=theta
    obj.persist=persist; obj.persist_radius=1.; obj._streak=None; obj.platt_a=0.; obj.platt_b=platt_b
    obj.compare_mtu3d=compare
    locs=torch.zeros((64,3)); locs[:,0]=torch.arange(64)*.002
    cache=dict(highres_point_locs=locs, highres_backbone_features=torch.zeros((64,1088)))
    batch=dict(query_locs=torch.zeros((1,1,6)), real_obj_pad_masks=torch.ones((1,1),dtype=torch.bool))
    return obj, cache, batch

def test_same_input_proposer(armdir='abl_nogate'):
    # CONF360 fixture (gated, P_raw ~ 0: persistence 2 -> winner at the 2nd decision) plus two UND-ABL cases:
    # gated with P_raw ~ 1 (q = sigmoid(3) <= P_raw -> 'mtu3d_more_confident') and the abl_nogate configuration
    # (theta_q 0, persist 1, compare_mtu3d False -> winner at every decision).  Instrumented == plain, member capture complete.
    sys.path.insert(0, str(H / armdir))
    import p1_proposals_abl as mod
    assert sha(mod.__file__) == PPIN
    out = {}
    for name, theta, persist, compare, pb, want in (('gated_low_praw', .6, 2, True, -10., [False, True]),
                                                     ('gated_high_praw', .6, 2, True, 10., [False, False]),
                                                     ('nogate_high_praw', 0., 1, False, 10., [True, True])):
        obj, cache, batch = _fixture(mod, theta, persist, compare, pb)
        shadow=copy.copy(obj); instrument(shadow)
        winners=[]; reasons=[]
        for dec in (4,5):
            args=(cache,np.eye(4,dtype=np.float32),'bed',batch,[0.],False)
            kw=dict(episode_identity='fixture',decision_index=dec)
            a=obj.propose(*args,**kw); b=shadow.propose(*args,**kw)
            assert a==b and obj.calls==shadow.calls
            assert len(shadow._active_members)==len(b[1]['proposals'])
            if a[0] is not None:
                k=a[1]['winner']; assert len(shadow._active_members[k][1])==a[0]['n']
            winners.append(a[0] is not None); reasons.append(a[1]['reason'])
        assert winners==want, (name, winners, reasons)
        out[name]=reasons
    assert out['gated_high_praw']==['mtu3d_more_confident','mtu3d_more_confident'] and out['nogate_high_praw']==['proposal_wins','proposal_wins']
    obj, cache, batch = _fixture(mod, .6, 2, True, -10.)
    shadow=copy.copy(obj); instrument(shadow)
    assert obj.propose(None,np.eye(4),'bed',batch,[0.],False)==shadow.propose(None,np.eye(4),'bed',batch,[0.],False)
    assert shadow._active_members==[]
    return dict(same_input_exact=True,persistence_unchanged=True,early_return_reset=True,nogate_compare_dropped=True,reasons=out)

def test_original_instrument_restores_gate(original_p1_path, armdir='abl_nogate'):
    # Documents the blocker: binding the ORIGINAL p1_proposals.propose (what CONF360 active_capture.instrument does) to the
    # abl_nogate proposer re-imposes q > P_raw; the ablation proposer (and its instrumented copy) does not.
    sys.path.insert(0, str(H / armdir))
    import p1_proposals_abl as mod
    orig = load('_p1_original_readonly', original_p1_path)
    obj, cache, batch = _fixture(mod, 0., 1, False, 10.)
    args=(cache,np.eye(4,dtype=np.float32),'bed',batch,[0.],False); kw=dict(episode_identity='fixture',decision_index=4)
    wrong = types.MethodType(orig.PointProposer.propose, copy.copy(obj))(*args, **kw)
    right = obj.propose(*args, **kw)
    assert wrong[0] is None and wrong[1]['reason'] == 'mtu3d_more_confident'
    assert right[0] is not None and right[1]['reason'] == 'proposal_wins'
    return dict(original_propose_reason=wrong[1]['reason'], ablation_propose_reason=right[1]['reason'], blocker_fixed=True)
'''

SCORER_OLD = ("    out = Path(a.out).resolve(); assert str(out).startswith(str(PUB / 'active_redesign_20261012')) or "
              "str(out).startswith(str(PUB / 'bare_active_osg_conf360_20261012_r1')), out\n")
SCORER_NEW = ("    out = Path(a.out).resolve(); assert str(out).startswith(str(PUB / 'bare_active_und_abl_conf360_20261019_r1')), out"
              "  # UND-ABL copy: the only line that differs from active_redesign_20261012/score_active_ref_v1.py (sha b41a6771)\n")


def main():
    assert not (H / 'build_manifest.json').exists(), 'already built'
    for p, h in SRC.items():
        assert sha(p) == h, ('source changed', str(p))
    t = (CONF / 'active_capture.py').read_text()
    t = replace_once(t, '"""Passive recorder: no semantic assets, weights, actions or inference values modified."""', AC_DOC, 'docstring')
    t = replace_once(t, "PPIN = '%s'\n" % P1_ORIG, "PPIN = '%s'  # UND-ABL: p1_proposals_abl.py\n" % P1_ABL, 'pin')
    t = replace_once(t, '    import p1_proposals as mod\n    assert sha(mod.__file__) == PPIN\n',
                     '    import p1_proposals_abl as mod  # UND-ABL: the proposer class the ablation worker instantiates\n'
                     '    assert sha(mod.__file__) == PPIN\n'
                     "    assert type(proposer) is mod.PointProposer, ('recorder must instrument the proposer the worker uses', type(proposer))\n",
                     'instrument')
    assert t.count('def test_same_input_proposer():') == 1
    head = t[:t.index('def test_same_input_proposer():')]
    write_new(H / 'active_capture_abl.py', head + AC_TAIL)
    s = (RED / 'score_active_ref_v1.py').read_text()
    write_new(H / 'score_active_ref_v1.py', replace_once(s, SCORER_OLD, SCORER_NEW, 'scorer guard'))
    assert sum(a != b for a, b in zip(s.splitlines(), (H / 'score_active_ref_v1.py').read_text().splitlines())) == 1
    with open(H / 'selection360.json', 'xb') as f:
        f.write((CONF / 'selection360.json').read_bytes())
    assert sha(H / 'selection360.json') == SRC[CONF / 'selection360.json']
    man = dict(schema='nav3r-und-abl-conf360-build/v1', created=time.time(), builder_sha256=sha(__file__),
               sources={str(p): h for p, h in SRC.items()},
               derived={'active_capture_abl.py': dict(source=str(CONF / 'active_capture.py'), source_sha256=SRC[CONF / 'active_capture.py'],
                                                      sha256=sha(H / 'active_capture_abl.py'),
                                                      patches=['docstring', 'PPIN -> p1_proposals_abl.py sha', 'instrument(): import p1_proposals_abl + class assert',
                                                               'test_same_input_proposer replaced (adds gated-high-P_raw and nogate cases)',
                                                               'test_original_instrument_restores_gate added']),
                        'score_active_ref_v1.py': dict(source=str(RED / 'score_active_ref_v1.py'), source_sha256=SRC[RED / 'score_active_ref_v1.py'],
                                                       sha256=sha(H / 'score_active_ref_v1.py'), patches=['output-root guard -> this package (1 line)']),
                        'selection360.json': dict(source=str(CONF / 'selection360.json'), sha256=sha(H / 'selection360.json'), patches=[])})
    with open(H / 'build_manifest.json', 'x') as f:
        f.write(json.dumps(man, indent=1))
    print(json.dumps({k: v['sha256'] for k, v in man['derived'].items()}, indent=1))


if __name__ == '__main__':
    main()
