"""In-loop implementation of the PREREG_MEMHORIZON_ZH.md memory policies as RUNTIME patches of the unchanged deployed
worker source (staging/memory_fix_20260921/code/scripts/mtu3d_objectnav_worker.py).  Mirrors mh_replay_v2.MapState
exactly (same per-frame-dedup -> filter order, same eviction keys, same coarse tier, same PTv3 max_points); validated by a
bare-driven capture with the policy active whose recorded map sha256 must equal the offline replay of the same policy.
apply(text, spec) -> patched source text.  spec = {"name": ..., "kind": lru|nearest|hybrid|twotier|protect|range, "cap": int,
                                                    + kappa | coarse_cap, coarse_voxel | tau_keep, budget | r_int}
The protect policy additionally needs protect_update(world_keys_source) to be called after P1 (see apply_protect_hook).
"""
import json

POLICY_SPECS = {
    'M0': dict(kind='lru', cap=131072), 'M1a': dict(kind='lru', cap=262144), 'M1b': dict(kind='lru', cap=524288),
    'M2a': dict(kind='nearest', cap=131072), 'M2b': dict(kind='nearest', cap=262144),
    'M3k2': dict(kind='hybrid', cap=131072, kappa=2.0), 'M3k5': dict(kind='hybrid', cap=131072, kappa=5.0), 'M3k10': dict(kind='hybrid', cap=131072, kappa=10.0),
    'M4': dict(kind='twotier', cap=131072, coarse_cap=131072, coarse_voxel=0.06),
    'M5t07': dict(kind='protect', cap=131072, tau_keep=0.7, budget=16384), 'M5t09': dict(kind='protect', cap=131072, tau_keep=0.9, budget=16384),
    'M6': dict(kind='range', cap=131072, r_int=3.5),
}

HELPERS = '''
NAV3R_MH = {"spec": %s, "pose": None, "protected": {}, "coarse": None, "prep_src": None, "prep_agent": None}
_MH_OFF = 1 << 20


def _mh_vkeys(points, voxel):
    g = np.floor(np.asarray(points, np.float32) / np.float32(voxel)).astype(np.int64) + _MH_OFF
    return (g[:, 0] << 42) | (g[:, 1] << 21) | g[:, 2]


def _mh_coarse_merge(pts, cols, conf, obs, last):
    spec = NAV3R_MH["spec"]; cv = spec["coarse_voxel"]; cs = NAV3R_MH["coarse"]
    if cs is None:
        cs = dict(points=np.empty((0, 3), np.float32), colors=np.empty((0, 3), np.uint8), conf=np.empty((0,), np.float32), obs=np.empty((0,), np.float32), last=np.empty((0,), np.int64))
    ap = np.concatenate((cs["points"], pts)); ac = np.concatenate((cs["colors"], cols)); af = np.concatenate((cs["conf"], conf)); ao = np.concatenate((cs["obs"], obs)); al = np.concatenate((cs["last"], last))
    if not len(ap):
        NAV3R_MH["coarse"] = cs; return
    uk, inv = np.unique(_mh_vkeys(ap, cv), return_inverse=True); inv = inv.reshape(-1)
    osum = np.zeros(len(uk), np.float32); lmax = np.full(len(uk), -1, np.int64); np.add.at(osum, inv, ao); np.maximum.at(lmax, inv, al)
    q = np.argsort(-af, kind="stable"); _, first = np.unique(inv[q], return_index=True); sel = q[first]; sv = inv[sel]
    if len(sel) > spec["coarse_cap"]:
        k = np.lexsort((-af[sel], -lmax[sv]))[:spec["coarse_cap"]]; sel = sel[k]; sv = sv[k]
    o = np.argsort(uk[sv], kind="stable"); sel = sel[o]; sv = sv[o]
    NAV3R_MH["coarse"] = dict(points=ap[sel], colors=ac[sel], conf=af[sel], obs=osum[sv], last=lmax[sv])


def mh_protect_update(map_points, map_idx, prob, step):
    spec = NAV3R_MH["spec"]; prot = NAV3R_MH["protected"]
    valid = map_idx < len(map_points); k = _mh_vkeys(map_points[map_idx[valid]], 0.03); p = prob[valid]
    for key in k[p > spec["tau_keep"]].tolist():
        prot[key] = step
    for key in k[p < 0.5].tolist():
        prot.pop(key, None)
    if len(prot) > spec["budget"]:
        for key, _ in sorted(prot.items(), key=lambda t: t[1])[:len(prot) - spec["budget"]]:
            del prot[key]


'''


def _patch(text, anchor, addition, where):
    assert text.count(anchor) == 1, (text.count(anchor), anchor[:70])
    return text.replace(anchor, addition + anchor if where == 'before' else anchor + addition)


def apply(text, spec):
    spec = dict(spec); assert spec['kind'] in ('lru', 'nearest', 'hybrid', 'twotier', 'protect', 'range')
    text = _patch(text, "class CumulativeZPlusM:\n", HELPERS % json.dumps(spec), 'before')
    # camera pose of the current update (nearest / hybrid / range)
    text = _patch(text, '''        pose = np.asarray(current_sensor_pose_c2w, dtype=np.float32)
        points_world = points_gl @ pose[:3, :3].T + pose[:3, 3]
        finite_world = np.isfinite(points_world).all(axis=1) & np.isfinite(conf)
''', '''        NAV3R_MH["pose"] = pose.copy()
''', 'after')
    # M6: integration-range filter AFTER the per-frame voxel de-dup (exactly where mh_replay applies it)
    text = _patch(text, '''        new_count = np.ones(len(points), dtype=np.float32)
        new_last = np.full(len(points), self.step, dtype=np.int64)
        all_points = np.concatenate((self.points, points), axis=0)
        all_colors = np.concatenate((self.colors, colors), axis=0)
        all_confidence = np.concatenate((self.confidence, confidence), axis=0)
''', '''        if NAV3R_MH["spec"]["kind"] == "range" and len(points):
            _m = np.linalg.norm(points - NAV3R_MH["pose"][:3, 3], axis=1) <= NAV3R_MH["spec"]["r_int"]
            points, colors, confidence = points[_m], colors[_m], confidence[_m]
''', 'before')
    # eviction: policy block runs first and leaves <= cap voxels; the deployed block then never triggers (cap >= its limit)
    text = _patch(text, '''        if len(selected) > self.maximum_points:
            _evict = os.environ.get("NAV3R_MEMORY_EVICT", "confidence").strip().lower()
''', '''        _mh = NAV3R_MH["spec"]
        self.maximum_points = max(int(self.maximum_points), int(_mh["cap"]))
        if len(selected) > int(_mh["cap"]):
            _c = all_confidence[selected]; _last = last_observed[selected_voxel]
            if _mh["kind"] in ("lru", "range", "twotier"):
                _order = np.lexsort((-_c, -_last))
            elif _mh["kind"] in ("nearest", "hybrid"):
                _p = all_points[selected].astype(np.float64); _pose = NAV3R_MH["pose"]
                _d = np.hypot(_p[:, 0] - float(_pose[0, 3]), _p[:, 2] - float(_pose[2, 3]))
                _order = np.lexsort((-_c, -_last, _d)) if _mh["kind"] == "nearest" else np.lexsort((-_c, (self.step - _last) + _mh["kappa"] * _d))
            elif _mh["kind"] == "protect":
                _uk = ((unique_grid[selected_voxel].astype(np.int64) + _MH_OFF)[:, 0] << 42) | ((unique_grid[selected_voxel].astype(np.int64) + _MH_OFF)[:, 1] << 21) | (unique_grid[selected_voxel].astype(np.int64) + _MH_OFF)[:, 2]
                _prot = np.isin(_uk, np.fromiter(NAV3R_MH["protected"].keys(), np.int64, len(NAV3R_MH["protected"]))) if NAV3R_MH["protected"] else np.zeros(len(_uk), bool)
                _order = np.lexsort((-_c, -_last, ~_prot))
            if _mh["kind"] == "twotier":
                _ev = selected[_order[int(_mh["cap"]):]]
                _mh_coarse_merge(all_points[_ev], all_colors[_ev], all_confidence[_ev], observation_sum[inverse[_ev]], last_observed[inverse[_ev]])
            selected = selected[_order[:int(_mh["cap"])]]
            selected_voxel = inverse[selected]
''', 'before')
    # episode reset clears the policy state
    text = _patch(text, '''        self.confidence = np.empty((0,), dtype=np.float32)
        self.observation_count = np.empty((0,), dtype=np.float32)
        self.last_observed_step = np.empty((0,), dtype=np.int64)
        self.step = 0
        self.last_attempt_runtime = {}
''', '''        NAV3R_MH["pose"] = None; NAV3R_MH["protected"] = {}; NAV3R_MH["coarse"] = None; NAV3R_MH["prep_src"] = None; NAV3R_MH["prep_agent"] = None
''', 'after')
    # decision-time PTv3 input: coarse tier points (M4) + PTv3 max_points = total policy capacity; keep the prepare indices (M5)
    text = _patch(text, '''        package = {
            "point_cloud_world": cumulative.points,
            "point_colors_uint8": cumulative.colors,
            "point_confidence": cumulative.confidence,
            "point_observation_count": cumulative.observation_count,
            "point_age": cumulative.age,
        }
''', '''        if NAV3R_MH["spec"]["kind"] == "twotier" and NAV3R_MH["coarse"] is not None and len(NAV3R_MH["coarse"]["points"]):
            _cs = NAV3R_MH["coarse"]; _cv = NAV3R_MH["spec"]["coarse_voxel"]
            _fine_c = np.unique(_mh_vkeys(cumulative.points, _cv)) if len(cumulative.points) else np.empty(0, np.int64)
            _m = ~np.isin(_mh_vkeys(_cs["points"], _cv), _fine_c)
            _cage = (cumulative.step - 1 - _cs["last"][_m]).clip(min=0).astype(np.float32)
            package = {"point_cloud_world": np.concatenate((cumulative.points, _cs["points"][_m])), "point_colors_uint8": np.concatenate((cumulative.colors, _cs["colors"][_m])),
                       "point_confidence": np.concatenate((cumulative.confidence, _cs["conf"][_m])), "point_observation_count": np.concatenate((cumulative.observation_count, _cs["obs"][_m])),
                       "point_age": np.concatenate((cumulative.age, _cage))}
''', 'after')
    text = _patch(text, '''        point_input = numpy_ptv3_to_torch(prepared, device=device)
        last_pre_ptv3_coordinate_control = None
''', '''        NAV3R_MH["prep_src"] = np.asarray(prepared["source_indices"], np.int64); NAV3R_MH["prep_agent"] = np.asarray(prepared["agent_coord"], np.float32)
''', 'before')
    text = _patch(text, "    def update_point_branch(\n", '''    preprocess = __import__("dataclasses").replace(preprocess, max_points=int(NAV3R_MH["spec"]["cap"]) + int(NAV3R_MH["spec"].get("coarse_cap", 0)))
''', 'before')
    return text


def protect_hook_code(proposer_var='proposer'):
    """code inserted right after the P1 proposal call (closed loop) or at the capture block (validation capture): updates the
    M5 protected set from the re-encoded point probabilities of THIS decision exactly as mh_replay (prepare indices + kd-tree)."""
    return '''        if NAV3R_MH["spec"]["kind"] == "protect" and point_cache is not None and NAV3R_MH["prep_src"] is not None and str(current_goal_category).strip().lower() in ("bed", "chair", "plant", "sofa", "toilet", "tv_monitor"):
            from scipy.spatial import cKDTree as _KD
            _feats = point_cache["highres_backbone_features"]; _locs = point_cache["highres_point_locs"].detach().float().cpu().numpy()
            _gi = ["bed", "chair", "plant", "sofa", "toilet", "tv_monitor"].index(str(current_goal_category).strip().lower())
            with torch.no_grad():
                _prob = torch.cat([torch.softmax(%s.head(_feats[_i:_i + 131072].to(%s.device).float()), -1)[:, _gi] for _i in range(0, int(_feats.shape[0]), 131072)]).float().cpu().numpy()
            _dm, _perm = _KD(NAV3R_MH["prep_agent"]).query(_locs, k=1)
            mh_protect_update(cumulative.points, NAV3R_MH["prep_src"][_perm], _prob, cumulative.step)
''' % (proposer_var, proposer_var)
