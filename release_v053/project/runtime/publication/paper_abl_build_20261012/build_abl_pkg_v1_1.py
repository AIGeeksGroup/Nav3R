"""Build bare_paper_ablations_20261012_r2 (paper ablation suite on the full val 1000, 2026-10-12).
Reads the E1+P1 package (read-only); every code change is an asserted single replacement; refuses an existing target;
verifies the source package is unchanged afterwards.  Files written only inside the new package."""
import hashlib, json, shutil, sys, time
from pathlib import Path

PUB = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication')
SRC = PUB / 'bare_redo_closedloop_e1p1_20261008_r1'
H = PUB / 'bare_paper_ablations_20261012_r2'
HERE = Path(__file__).resolve().parent
WS_CATALOG = PUB / 'paper_ws_bank_20261012/ws_catalog.json'


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def snap(p): return {str(x.relative_to(p)): (x.stat().st_size, x.stat().st_mtime_ns) for x in p.iterdir() if x.is_file()}


class Patcher:
    def __init__(self, text): self.t = text; self.log = []

    def rep(self, old, new, note):
        n = self.t.count(old); assert n == 1, (note, n, old[:100]); self.t = self.t.replace(old, new); self.log.append(note)

    def rep_all(self, old, new, count, note):
        n = self.t.count(old); assert n == count, (note, n, old[:100]); self.t = self.t.replace(old, new); self.log.append(note)


# ------------------------------------------------------------------ runner
def runner(text):
    p = Patcher(text)
    p.rep('"""E1+P1 closed-loop scheduler', '"""PAPER ABLATIONS 2026-10-12 (build_abl_pkg_v1_1.py): copy of the E1+P1 scheduler; arms = ablation_arms.json conditions on top of\n'
          'the E1+P1 spec (same components / protocol), arm-major queue order, per-arm ablation env (NAV3R_P1_CONTROL etc.).  Original docstring:\n'
          'E1+P1 closed-loop scheduler', 'docstring')
    p.rep("SHM = Path('/dev/shm/nav3r_redo_closedloop_e1p1_20261008')", "SHM = Path('/dev/shm/nav3r_paper_abl_20261012')", 'shm')
    p.rep("PKG_FILES = ('redo_runner_entry_v1.py', 'e1p1_worker_entry_v1.py',", "PKG_FILES = ('redo_runner_entry_v1.py', 'e1p1abl_worker_entry_v1.py',", 'pkg entry')
    p.rep("'writeoff_control.py', 'selection1000.json', 'navfix_expected_fp.json')", "'writeoff_control.py', 'selection1000.json', 'navfix_expected_fp.json', 'p1_proposals_abl.py', 'ablation_arms.json')", 'pkg files')
    p.rep("PREREG_FINAL = 'PREREG_E1P1_ADDENDUM_ZH.md'", "PREREG_FINAL = 'PREREG_PAPER_ABLATIONS_ZH.md'", 'prereg final')
    p.rep("PREREG_DRAFT = 'PREREG_E1P1_ADDENDUM_DRAFT_ZH.md'", "PREREG_DRAFT = 'PREREG_PAPER_ABLATIONS_DRAFT_ZH.md'", 'prereg draft')
    p.rep("\n\ndef setup(components, caps, replace):", '''

ABL_FILE = 'ablation_arms.json'


def abl_arms(comp):
    """ablation arms = the E1+P1 arm spec (components json) + per-arm controls from ablation_arms.json (pinned)."""
    base = CV.derive_arms(comp)['e1p1']; spec = json.loads((P / ABL_FILE).read_text()); out = {}
    for name, a in spec['arms'].items():
        assert name.startswith('abl_') and '_chunk' not in name, name
        s = json.loads(json.dumps(base)); s['worker_entry'] = 'e1p1abl_worker_entry_v1.py'; s['point_control'] = a['point_control']; s['ablation'] = a
        for k, v in (a.get('p1_override') or {}).items():
            s['p1'][k] = v
        s['description'] = 'ABLATION ' + name + ': ' + a['description'] + ' | base: ' + base['description']
        out[name] = s
    return out


def setup(components, caps, replace):''', 'abl_arms')
    p.rep_all("    arms = CV.derive_arms(comp)\n", "    arms = abl_arms(comp)\n", 2, 'arms derive x2')
    p.rep("job_mib={'e1p1': 11800}", "job_mib={a_: 11800 for a_ in arms}", 'job_mib')
    p.rep("    assert 'NAV3R_TEACHER_PATH' not in env and 'NAV3R_CAPTURE_ROOT' not in env and c['split'] == 'val'\n", '''    abl = spec['ablation']; ablc = json.loads((P / ABL_FILE).read_text())
    env.update(NAV3R_P1_CONTROL=abl['p1_control'], NAV3R_ABLATION_ARM=arm)
    if abl.get('update_schedule'):
        env['OBJECTNAV_V26_ZPLUSM_UPDATE_SCHEDULE'] = abl['update_schedule']
    if abl['p1_control'].startswith('wrong_scene'):
        assert sha(Path(ablc['ws_catalog'])) == ablc['ws_catalog_sha256'], 'wrong-scene catalog changed'
        env.update(NAV3R_WS_CATALOG=ablc['ws_catalog'], NAV3R_WS_CATALOG_SHA256=ablc['ws_catalog_sha256'])
    assert 'NAV3R_TEACHER_PATH' not in env and 'NAV3R_CAPTURE_ROOT' not in env and c['split'] == 'val'
''', 'config env')
    p.rep("def smoke(gpu, indices):", "def smoke(gpu, indices, arm):", 'smoke sig')
    p.rep("        return shard('e1p1', gpu, f'smoke_e1p1_g{gpu}_{int(time.time())}', indices)", "        return shard(arm, gpu, f'smoke_{arm}_g{gpu}_{int(time.time())}', indices)", 'smoke shard')
    p.rep("    if a.mode == 'smoke': sys.exit(smoke(a.gpu, [int(i) for i in a.indices.split(',')]))", "    if a.mode == 'smoke': sys.exit(smoke(a.gpu, [int(i) for i in a.indices.split(',')], a.arm))", 'smoke cli')
    p.rep("    for k, ch in enumerate(chunks):\n        for a in arms:\n", "    for a in arms:  # arm-major: the arms run in the given (priority) order\n        for k, ch in enumerate(chunks):\n", 'arm-major')
    return p


# ------------------------------------------------------------------ worker entry
RAW_BLOCK = '''        if len(selected) > self.maximum_points:
            # PAPER ABLATION abl_raw: the raw Habitat RGB-D map uses the SAME memory policy as the reconstruction map
            # (mh_policy_patch: protected voxels first, then most recently observed), not lexicographic subsampling.
            _mh = NAV3R_MH["spec"]; _last = last_observed[selected_voxel]
            if _mh["kind"] == "protect" and NAV3R_MH["protected"]:
                _ug = unique_grid[selected_voxel].astype(np.int64) + _MH_OFF
                _uk = (_ug[:, 0] << 42) | (_ug[:, 1] << 21) | _ug[:, 2]
                _prot = np.isin(_uk, np.fromiter(NAV3R_MH["protected"].keys(), np.int64, len(NAV3R_MH["protected"])))
            else:
                _prot = np.zeros(len(selected), bool)
            keep = np.sort(np.lexsort((-_last, ~_prot))[: self.maximum_points])
            selected = selected[keep]
            selected_voxel = selected_voxel[keep]
'''
RAW_OLD = '''        if len(selected) > self.maximum_points:
            # Even deterministic sampling in lexicographic voxel order avoids
            # retaining only the newest camera view when the map is full.
            keep = np.linspace(
                0, len(selected) - 1, self.maximum_points, dtype=np.int64
            )
            selected = selected[keep]
            selected_voxel = selected_voxel[keep]
'''
RAW_RESET_OLD = '''        self.last_attempt_runtime: dict[str, Any] = {}

    def reset_stream_session(self) -> None:
        # Raw RGB-D has no hidden recurrent reconstruction state.
'''
RAW_RESET_NEW = '''        self.last_attempt_runtime: dict[str, Any] = {}
        NAV3R_MH["protected"] = {}; NAV3R_MH["prep_src"] = None; NAV3R_MH["prep_agent"] = None  # PAPER ABLATION abl_raw: reset policy state

    def reset_stream_session(self) -> None:
        # Raw RGB-D has no hidden recurrent reconstruction state.
'''
ABL_SETUP = '''    NAV3R_P1C = os.environ["NAV3R_P1_CONTROL"]
    assert NAV3R_P1C == bare_spec["ablation"]["p1_control"] and NAV3R_P1C in ("none", "ptv3_zero", "feature_shuffle", "nogate", "wrong_scene_1", "wrong_scene_2", "wrong_scene_3")
    assert (NAV3R_P1C == "nogate") == (not bool(bare_spec["p1"].get("compare_mtu3d", True)))
    assert proposer.compare_mtu3d == bool(bare_spec["p1"].get("compare_mtu3d", True))

    def nav3r_p1_control(cache, identity, decision):
        # PAPER ABLATION: point-feature controls applied to the P1 input (and to the M5 protection, which reads the same features)
        if cache is None or NAV3R_P1C not in ("ptv3_zero", "feature_shuffle"):
            return cache
        c2 = dict(cache); f = cache["highres_backbone_features"]
        if NAV3R_P1C == "ptv3_zero":
            c2["highres_backbone_features"] = torch.zeros_like(f)
        else:
            g = torch.Generator(device="cpu"); g.manual_seed(int(hashlib.sha256(("fshuf|%s|%d" % (identity, decision)).encode()).hexdigest()[:15], 16))
            c2["highres_backbone_features"] = f[torch.randperm(int(f.shape[0]), generator=g).to(f.device)]
        return c2

    class NAV3R_WrongScene:
        # PAPER ABLATION wrong_scene_k: the encoded point map is replaced by the k-th donor (HM3D-train scene, same goal category,
        # matched decision index) placed relative to the current reference camera; donor choice depends only on identities
        def __init__(self, catalog_path, catalog_sha, rank):
            raw = open(catalog_path, "rb").read()
            assert hashlib.sha256(raw).hexdigest() == catalog_sha, "wrong-scene catalog sha256"
            self.cat = json.loads(raw)["categories"]; self.rank = int(rank); assert self.rank in (1, 2, 3)
            self.cache = {}; self.last = None

        def donor(self, identity, category):
            pool = self.cat[category]
            return sorted(pool, key=lambda e: hashlib.sha256(("nav3r-ws-donor-v1|%s|%s" % (identity, e["identity"])).encode()).hexdigest())[self.rank - 1]

        def substitute(self, package, ref_c2w, scene, identity, decision, category):
            import io
            e = self.donor(identity, str(category).strip().lower())
            assert e["scene"] != str(scene).split("/")[-1].split(".")[0], "donor from the current scene"
            d = e["decisions"][min(int(decision), len(e["decisions"]) - 1)]
            if d["file"] not in self.cache:
                raw = open(d["file"], "rb").read(); assert hashlib.sha256(raw).hexdigest() == d["file_sha256"], "donor file sha256"
                z = np.load(io.BytesIO(raw)); self.cache = {d["file"]: {k: z[k] for k in z.files}}
            z = self.cache[d["file"]]; ref = np.asarray(ref_c2w, np.float64)
            world = (z["points_rel"].astype(np.float64) @ ref[:3, :3].T + ref[:3, 3]).astype(np.float32)
            self.last = dict(donor_identity=e["identity"], donor_scene=e["scene"], donor_decision=int(d["decision"]), n_points=int(len(world)), current_decision=int(decision))
            return {"point_cloud_world": world, "point_colors_uint8": z["colors"], "point_confidence": z["conf"], "point_observation_count": z["obs"], "point_age": z["age"]}

    NAV3R_WS = None
    if NAV3R_P1C.startswith("wrong_scene"):
        NAV3R_WS = NAV3R_WrongScene(os.environ["NAV3R_WS_CATALOG"], os.environ["NAV3R_WS_CATALOG_SHA256"], int(NAV3R_P1C[-1]))
'''


def entry(text):
    p = Patcher(text)
    p.rep('"""E1+P1 closed-loop worker wrapper', '"""PAPER ABLATIONS 2026-10-12 (build_abl_pkg_v1_1.py): copy of the E1+P1 worker wrapper + ablation controls (raw-map memory\n'
          'policy, P1 feature controls, wrong-scene substitution, no-gate proposer).  Original docstring:\nE1+P1 closed-loop worker wrapper', 'docstring')
    p.rep('assert ARM == "e1p1" and SPEC == CFG["arms"][ARM]', 'assert ARM in CFG["arms"] and ARM.startswith("abl_") and SPEC == CFG["arms"][ARM]', 'arm')
    p.rep('assert hashlib.sha256((P / "p1_proposals.py").read_bytes()).hexdigest() == CFG["code_sha256"]["p1_proposals.py"]',
          'assert hashlib.sha256((P / "p1_proposals_abl.py").read_bytes()).hexdigest() == CFG["code_sha256"]["p1_proposals_abl.py"]', 'proposer sha')
    p.rep('patch("    model.stage2_runner = stage2_runner\\n", \'\'\'    from writeoff_control import WriteControl',
          'def replace_once(old, new):\n    global text\n    assert text.count(old) == 1, (text.count(old), old[:60])\n    text = text.replace(old, new)\n\n\n'
          'replace_once(%r, %r)  # abl_raw memory policy\n' % (RAW_OLD, RAW_BLOCK) +
          'replace_once(%r, %r)  # raw-map reset clears the policy state\n' % (RAW_RESET_OLD, RAW_RESET_NEW) +
          'replace_once("        prepared = prepare_sonata_from_sim3_aligned_navr1_package(\\n            package,\\n", "        if NAV3R_WS is not None:\\n'
          '            package = NAV3R_WS.substitute(package, np.asarray(reference_pose, dtype=np.float32), str(current_scene_id), str(current_episode_identity), int(current_decision_index), str(current_goal_category))\\n'
          '        prepared = prepare_sonata_from_sim3_aligned_navr1_package(\\n            package,\\n")  # wrong-scene substitution before the PTv3 input is prepared\n\n'
          'patch("    model.stage2_runner = stage2_runner\\n", \'\'\'    from writeoff_control import WriteControl', 'text patches')
    p.rep('    from p1_proposals import PointProposer, insert_winner\n', '    from p1_proposals_abl import PointProposer, insert_winner\n', 'import abl proposer')
    p.rep('    assert args.candidate_local_control_mode == "none"\n', '    assert args.candidate_local_control_mode == bare_spec["ablation"]["point_control"]\n', 'point control')
    p.rep("    last_p1_audit = None\n    last_gate = None\n''', \"before\")", "    last_p1_audit = None\n    last_gate = None\n" + ABL_SETUP + "''', \"before\")", 'abl setup')
    p.rep('        if point_cache is not None:\n            p1_winner, p1_audit = proposer.propose(point_cache, point_reference_pose_c2w,',
          '        p1_cache = nav3r_p1_control(point_cache, current_episode_identity, int(current_decision_index))\n        if point_cache is not None:\n            p1_winner, p1_audit = proposer.propose(p1_cache, point_reference_pose_c2w,', 'p1 control')
    p.rep('        if NAV3R_MH["spec"]["kind"] == "protect" and point_cache is not None and NAV3R_MH["prep_src"] is not None',
          '        if NAV3R_MH["spec"]["kind"] == "protect" and point_cache is not None and not NAV3R_P1C.startswith("wrong_scene") and NAV3R_MH["prep_src"] is not None', 'protect off for ws')
    p.rep('            _feats = point_cache["highres_backbone_features"]; _locs', '            _feats = p1_cache["highres_backbone_features"]; _locs', 'protect feats')
    p.rep('            point_control=args.candidate_local_control_mode,\n', '            point_control=args.candidate_local_control_mode, p1_control=NAV3R_P1C, ws_donor=(NAV3R_WS.last if NAV3R_WS is not None else None),\n', 'audit fields')
    return p


# ------------------------------------------------------------------ proposer
def proposer(text):
    p = Patcher(text)
    p.rep("        self.persist = int(spec.get('persist', 1)); self.persist_radius = float(spec.get('persist_radius_m', 1.0)); self._streak = None  # (identity, last decision index, length, centre)\n",
          "        self.persist = int(spec.get('persist', 1)); self.persist_radius = float(spec.get('persist_radius_m', 1.0)); self._streak = None  # (identity, last decision index, length, centre)\n"
          "        self.compare_mtu3d = bool(spec.get('compare_mtu3d', True))  # PAPER ABLATION abl_nogate: False drops the q > P_raw comparison\n", 'compare flag')
    p.rep("        if q_best <= p_raw: audit['reason'] = 'mtu3d_more_confident'; return None, audit\n",
          "        if self.compare_mtu3d and q_best <= p_raw: audit['reason'] = 'mtu3d_more_confident'; return None, audit\n", 'compare gate')
    return p


ARMS = {
    'abl_raw': dict(point_control='raw_rgbd_ptv3', p1_control='none', description='Raw Habitat RGB-D accumulation (stride 2, 0.5-5 m, unit confidence, 3 cm voxels, cap 131072) through the same P1 interface, memory policy M5t09, weights and thresholds (no learned reconstruction)'),
    'abl_ws1': dict(point_control='none', p1_control='wrong_scene_1', description='wrong-scene donor 1: point map replaced by an HM3D-train scene of the same goal category at the matched decision index'),
    'abl_coord': dict(point_control='pre_ptv3_axis_scramble', p1_control='none', description='coordinate corruption: independent per-axis derangement of the point coordinates before PTv3 (existing worker control)'),
    'abl_nogate': dict(point_control='none', p1_control='nogate', p1_override=dict(theta_q=0.0, persist=1, compare_mtu3d=False), description='gate removed: the best verified proposal is inserted whenever one exists (no q threshold, no MTU3D comparison, no persistence)'),
    'abl_ptv3zero': dict(point_control='none', p1_control='ptv3_zero', description='PTv3 features zeroed at the P1 input (semantic head, verifier, M5 protection)'),
    'abl_fshuf': dict(point_control='none', p1_control='feature_shuffle', description='PTv3 features randomly permuted across points (distribution kept, location binding broken)'),
    'abl_everyobs': dict(point_control='none', p1_control='none', update_schedule='every_observation', description='admission ablation: every observation (incl. rotation-only) is committed to the map'),
    'abl_ws2': dict(point_control='none', p1_control='wrong_scene_2', description='wrong-scene donor 2'),
    'abl_ws3': dict(point_control='none', p1_control='wrong_scene_3', description='wrong-scene donor 3'),
}
PRIORITY = ['abl_raw', 'abl_ws1', 'abl_coord', 'abl_nogate', 'abl_ptv3zero', 'abl_fshuf', 'abl_everyobs', 'abl_ws2', 'abl_ws3']


def main():
    assert not H.exists()
    assert WS_CATALOG.exists(), 'build the wrong-scene bank first'
    before = snap(SRC)
    pr = runner((SRC / 'run_redo_closedloop_e1p1_v1.py').read_text())
    pe = entry((SRC / 'e1p1_worker_entry_v1.py').read_text())
    pp = proposer((SRC / 'p1_proposals.py').read_text())
    for name, t in (('runner', pr.t), ('entry', pe.t), ('proposer', pp.t)):
        compile(t, name, 'exec')
    H.mkdir()
    copies = {}
    for f in ('redo_runner_entry_v1.py', 'components_e1p1_v1.py', 'components_v1_1.py', 'p1_proposals.py', 'mh_policy_patch.py', 'writeoff_control.py',
              'selection1000.json', 'navfix_expected_fp.json', 'depthspin_validate_v1.py', 'redo_closedloop_validate_e1p1_v1.py', 'redo_closedloop_compare_e1p1_v1.py'):
        shutil.copyfile(SRC / f, H / f); assert sha(H / f) == sha(SRC / f); copies[f] = sha(H / f)
    (H / 'run_paper_ablations_v1.py').write_text(pr.t)
    (H / 'e1p1abl_worker_entry_v1.py').write_text(pe.t)
    (H / 'p1_proposals_abl.py').write_text(pp.t)
    (H / 'ablation_arms.json').write_text(json.dumps(dict(schema='nav3r-paper-ablations/v1', created=time.time(), arms=ARMS, priority=PRIORITY,
                                                         ws_catalog=str(WS_CATALOG), ws_catalog_sha256=sha(WS_CATALOG)), indent=1))
    shutil.copyfile(HERE / 'PREREG_PAPER_ABLATIONS_ZH.md', H / 'PREREG_PAPER_ABLATIONS_ZH.md')
    man = dict(schema='nav3r-paper-ablations-build/v1', created=time.time(), builder_sha256=sha(__file__), source=str(SRC), copies=copies,
               patched={'run_paper_ablations_v1.py': dict(source_sha256=sha(SRC / 'run_redo_closedloop_e1p1_v1.py'), sha256=sha(H / 'run_paper_ablations_v1.py'), patches=pr.log),
                        'e1p1abl_worker_entry_v1.py': dict(source_sha256=sha(SRC / 'e1p1_worker_entry_v1.py'), sha256=sha(H / 'e1p1abl_worker_entry_v1.py'), patches=pe.log),
                        'p1_proposals_abl.py': dict(source_sha256=sha(SRC / 'p1_proposals.py'), sha256=sha(H / 'p1_proposals_abl.py'), patches=pp.log)},
               ablation_arms_sha256=sha(H / 'ablation_arms.json'), prereg_sha256=sha(H / 'PREREG_PAPER_ABLATIONS_ZH.md'))
    (H / 'build_manifest_abl.json').write_text(json.dumps(man, indent=1))
    assert snap(SRC) == before, 'source package changed?!'
    print(json.dumps({k: v['patches'] for k, v in man['patched'].items()}, indent=1))


if __name__ == '__main__':
    main()
