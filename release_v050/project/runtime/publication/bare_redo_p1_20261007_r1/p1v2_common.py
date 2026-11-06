"""build-p1 (redo 2026-10-07, PLAN_REDO_ZH.md section 2): shared code of the P1/S1 point-branch training pipeline v2.

* MapState: exact offline replay of the deployed cumulative ZPlusM map (CumulativeZPlusM._merge of
  staging/memory_fix_20260921/code/scripts/mtu3d_objectnav_worker.py, sha a7c52c11...) for the memory policies M0 (= deployed
  LRU 131072, NAV3R_MEMORY_EVICT=lru) and M5t09 (mh_policy_patch.py 'protect', the deployed P3mh policy).  Merge / eviction /
  protection logic is copied VERBATIM from bare_memhorizon_20261001_r1/mh_replay_v3.py (MapState, kinds lru + protect).
  NEW in v2: transactional ROLLBACK.  The deployed worker rolls the map back to the previous arrays when an update raises
  AFTER _merge (update_point_branch: preflight 'Only N trusted voxels remain' -> except: cumulative.* = previous_*), but the
  inflow buffer has already recorded that merge.  A rolled-back merge is visible in the inflow as a repeated map step
  (next recorded update_steps value == the rolled-back one) or as recorded map_step == replay step - 1 at the decision;
  the replay restores the pre-merge snapshot in both cases (one level is sufficient: the worker restores the arrays held
  before THIS update, and a rejected update never commits).  Rollbacks are counted; a rollback on a map at the cap is a
  hard error (policy-dependent rejection would make the inflow non-replayable for other policies).
* deployed PTv3 preprocessing constants (verified against package_config / arms_depthspin.json p3mh_M5t09 and the worker)
* inflow index (complete episodes of the production chunks only, one chunk per identity), S2 partition, GT v1-format I/O.
"""
import glob, hashlib, json, os, time
from pathlib import Path
import numpy as np

R = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime')
P = R / 'publication'
PKG = Path(__file__).resolve().parent
CODE = R / 'staging/memory_fix_20260921/code'          # deployed code root (bare_depthspin_rerun_20261006_r1/package_config.json code_root)
CAP = P / 'bare_redo_train_capture_20261007_r1'
SPLIT = R / 'ptv3/bare_v182b_scene_split_S2_20260919.json'
SONATA = R / 'ptv3/checkpoints/sonata.pth'
GOAL_CATS = ['bed', 'chair', 'plant', 'sofa', 'toilet', 'tv_monitor']

# ---- deployed constants (p3mh_M5t09 arm of bare_depthspin_rerun_20261006_r1; worker preprocess at line ~5181 + mh patch)
DEPLOYED_ENV = {'NAV3R_PTV3_OVERCAP': 'uniform', 'NAV3R_PTV3_CONF_PERCENTILE': '5.0', 'NAV3R_MEMORY_EVICT': 'lru', 'NAV3R_RECON_FIX': 'aspect'}
DEPLOYED_PREP = dict(grid_size_m=0.02, max_points=131072, min_points=128, min_confidence=1.0e-5, confidence_percentile=5.0, max_range_m=12.0)
NORMAL_NEIGHBORS = 16
ENCODER_KW = dict(hidden_size=768, num_tokens=64, freeze_backbone=True, enable_flash=False, patch_size=128, shuffle_orders=False,
                  deterministic_inference_seed=20260805, initial_fusion_scale=0.01, retain_high_resolution_cache=True)
P1_FIXED = dict(tau=0.5, minpts=30, max_proposals=16, vox=0.10)   # fixed a priori (deployed arms_depthspin.json p1)
MIN_OBJECT_DECISION_INDEX = 4   # MTU3D min_decision_num=3 (data_utils.py:669-675): object decisions only from index 4 (audit F1)

VOXEL = 0.03; OFF = 1 << 20
POLICIES = {'M0': dict(kind='lru', cap=131072), 'M5t09': dict(kind='protect', cap=131072, tau_keep=0.9, budget=16384)}


def set_deployed_env():
    for k, v in DEPLOYED_ENV.items():
        if k in os.environ and os.environ[k] != v:
            raise RuntimeError(f'{k}={os.environ[k]} conflicts with the deployed value {v}')
        os.environ[k] = v


def sha256_file(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def vkeys(points, voxel):
    g = np.floor(np.asarray(points, np.float32) / np.float32(voxel)).astype(np.int64) + OFF
    return (g[:, 0] << 42) | (g[:, 1] << 21) | g[:, 2]


class MapState:
    """mh_replay_v3.MapState (kinds lru / protect, verbatim) + transactional rollback (v2)."""

    def __init__(self, spec):
        self.spec = spec; self.kind = spec['kind']; self.cap = int(spec['cap'])
        assert self.kind in ('lru', 'protect'), self.kind
        self.points = np.empty((0, 3), np.float32); self.colors = np.empty((0, 3), np.uint8); self.conf = np.empty((0,), np.float32)
        self.obs = np.empty((0,), np.float32); self.last = np.empty((0,), np.int64); self.step = 0
        self.protected = {}
        self._snap = None; self.n_rollbacks = 0; self.rollback_log = []
        self.merge_seconds = 0.0; self.n_merges = 0

    def age(self, last=None):
        last = self.last if last is None else last
        return (self.step - 1 - last).clip(min=0).astype(np.float32) if len(last) else np.empty((0,), np.float32)

    def sha(self):
        h = hashlib.sha256()
        for a, dt in ((self.points, np.float32), (self.colors, np.uint8), (self.conf, np.float32), (self.obs, np.float32), (self.last, np.int64)):
            h.update(np.ascontiguousarray(a, dtype=dt).tobytes())
        return h.hexdigest()

    # ---- v2: transactional rollback (arrays are replaced, never mutated, by merge -> references are an atomic snapshot)
    def _snapshot(self):
        return (self.points, self.colors, self.conf, self.obs, self.last, self.step)

    def _rollback(self, where):
        assert self._snap is not None, f'rollback requested without snapshot ({where})'
        n_before = len(self.points)
        self.points, self.colors, self.conf, self.obs, self.last, self.step = self._snap
        if len(self.points) >= self.cap or n_before >= self.cap:
            raise RuntimeError(f'rollback on a map at the cap ({where}): rejection could be policy-dependent')
        self._snap = None; self.n_rollbacks += 1; self.rollback_log.append(dict(where=where, step=int(self.step), n_rolled_back=int(n_before)))

    def merge_recorded(self, recorded_step, points, colors, conf, pose):
        """apply one recorded merge; recorded_step = worker cumulative.step at merge entry (inflow update_steps)."""
        recorded_step = int(recorded_step)
        if recorded_step == self.step - 1:
            self._rollback(f'repeated_step_{recorded_step}')
        if recorded_step != self.step:
            raise RuntimeError(f'inflow step {recorded_step} != replay step {self.step} (not explainable by one rollback)')
        self._snap = self._snapshot()
        self.merge(points, colors, conf, pose)

    def sync_decision(self, recorded_map_step):
        """at a decision: a last merge rejected right before the decision shows up as recorded map_step == step - 1."""
        recorded_map_step = int(recorded_map_step)
        if recorded_map_step == self.step - 1:
            self._rollback(f'decision_map_step_{recorded_map_step}')
        if recorded_map_step != self.step:
            raise RuntimeError(f'decision map_step {recorded_map_step} != replay step {self.step}')

    # ---- verbatim from mh_replay_v3.MapState.merge (kinds lru / protect)
    def merge(self, points, colors, conf, pose):
        t0 = time.perf_counter()
        n_new = len(points)
        all_points = np.concatenate((self.points, points), axis=0); all_colors = np.concatenate((self.colors, colors), axis=0); all_conf = np.concatenate((self.conf, conf), axis=0)
        all_count = np.concatenate((self.obs, np.ones(n_new, np.float32)), axis=0); all_last = np.concatenate((self.last, np.full(n_new, self.step, np.int64)), axis=0)
        if not len(all_points):
            self.step += 1; self.merge_seconds += time.perf_counter() - t0; self.n_merges += 1; return
        keys = vkeys(all_points, VOXEL)
        ukeys, inverse = np.unique(keys, return_inverse=True); inverse = inverse.reshape(-1)
        obs_sum = np.zeros(len(ukeys), np.float32); last_obs = np.full(len(ukeys), -1, np.int64)
        np.add.at(obs_sum, inverse, all_count); np.maximum.at(last_obs, inverse, all_last)
        qorder = np.argsort(-all_conf, kind='stable'); _, first = np.unique(inverse[qorder], return_index=True)
        selected = qorder[first]; sv = inverse[selected]
        if len(selected) > self.cap:
            c = all_conf[selected]; last = last_obs[sv]
            if self.kind == 'lru':
                order = np.lexsort((-c, -last))
            elif self.kind == 'protect':
                prot = np.isin(ukeys[sv], np.fromiter(self.protected.keys(), np.int64, len(self.protected))) if self.protected else np.zeros(len(sv), bool)
                order = np.lexsort((-c, -last, ~prot))
            else:
                raise ValueError(self.kind)
            keep = order[:self.cap]
            selected = selected[keep]; sv = sv[keep]
        o = np.argsort(ukeys[sv], kind='stable'); selected = selected[o]; sv = sv[o]
        self.points = all_points[selected]; self.colors = all_colors[selected]; self.conf = all_conf[selected]; self.obs = obs_sum[sv]; self.last = last_obs[sv]
        self.step += 1; self.merge_seconds += time.perf_counter() - t0; self.n_merges += 1

    def package(self):
        return dict(point_cloud_world=self.points, point_colors_uint8=self.colors, point_confidence=self.conf, point_observation_count=self.obs, point_age=self.age())

    def update_protection(self, map_idx, prob):
        """verbatim mh_replay_v3 (== mh_policy_patch.mh_protect_update with step = current cumulative step)."""
        valid = map_idx < len(self.points)
        k = vkeys(self.points[map_idx[valid]], VOXEL); p = prob[valid]
        for key in k[p > self.spec['tau_keep']].tolist():
            self.protected[key] = self.step
        for key in k[p < 0.5].tolist():
            self.protected.pop(key, None)
        if len(self.protected) > self.spec['budget']:
            for key, _ in sorted(self.protected.items(), key=lambda t: t[1])[:len(self.protected) - self.spec['budget']]:
                del self.protected[key]


def apply_inflow(states, z):
    """apply all merges of one inflow file to every MapState, then sync to the recorded decision map step."""
    steps = z['update_steps']; counts = z['update_counts']; poses = z['update_poses']
    pts, cols, conf = z['points'], z['colors'], z['confidence']; off = np.concatenate([[0], np.cumsum(counts)])
    for u in range(len(steps)):
        sl = slice(int(off[u]), int(off[u + 1]))
        for st in states.values():
            st.merge_recorded(int(steps[u]), pts[sl], cols[sl], conf[sl], poses[u])
    for st in states.values():
        st.sync_decision(int(z['map_step']))


def load_records(run_dirs, allow_duplicates=False):
    """complete records by identity; also which run dir holds the complete record.  Two complete records of one identity
    are a hard error (same rule as build-gt's GT v2 exporter) unless allow_duplicates (then the first is kept)."""
    recs = {}; src = {}; dups = []
    for d in run_dirs:
        for rf in sorted(glob.glob(str(Path(d) / 'rollout/records_*.jsonl'))):
            for l in open(rf):
                if l.strip() and l.endswith('\n'):
                    x = json.loads(l)
                    if x.get('status') != 'complete': continue
                    if x['identity_sha256'] in recs:
                        dups.append((x['identity_sha256'][:12], src[x['identity_sha256']], str(d))); continue
                    recs[x['identity_sha256']] = x; src[x['identity_sha256']] = str(d)
    if dups and not allow_duplicates:
        raise RuntimeError(f'identities with more than one complete record: {dups[:5]}')
    return recs, src


def inflow_index(run_glob=str(CAP / 'runs/cap_train_chunk*'), identities=None):
    """identity -> {decision: inflow path} from the chunk dir whose rollout record marks the episode complete (mh_replay_v3
    rule; a failed chunk leaves partial files elsewhere).  Only production chunks by default (no smoke_* dirs)."""
    dirs = sorted(glob.glob(run_glob)); recs, src = load_records(dirs); files = {}
    for ident, d in src.items():
        if identities is not None and ident not in identities:
            continue
        dd = {}
        for f in glob.glob(str(Path(d) / f'clouds/inflow_{ident}_*.npz')):
            dd[int(os.path.basename(f)[:-4].rsplit('_', 1)[1])] = f
        heads = glob.glob(str(Path(d) / f'clouds/head_{ident}_*.npz'))
        files[ident] = dict(inflow=dd, n_head=len(heads), run_dir=d)
    return files, recs


def partition_map():
    split = json.load(open(SPLIT))
    return {s: k for k in ('training', 'selection', 'confirmation') for s in split[f'{k}_scenes']}


def scene_of(rec):
    return str(rec['scene_id']).split('/')[-1].split('.')[0]


def gt_load(gt_root, ident, dec):
    """GT replay cloud, v1 format (bare_train_semantic_labels_20260920_r1/gt_clouds): xyz_rel_fp16 + origin, instance, targets, step."""
    p = Path(gt_root) / f'{ident}_{int(dec):04d}.npz'
    if not p.exists():
        return None
    g = np.load(p)
    return dict(xyz=g['xyz_rel_fp16'].astype(np.float32) + g['origin'], inst=g['instance'], targets=set(int(t) for t in g['targets']),
                step=(int(g['step']) if 'step' in g.files else None))


def nn_instance(gt, world, radius=0.10):
    """nearest GT point within radius -> instance id, else -1 (v1 rule, s1_prepare_clouds_v1 / s1_encode_prepared_v1)."""
    from scipy.spatial import cKDTree
    d, j = cKDTree(gt['xyz']).query(world, k=1, distance_upper_bound=radius)
    return np.where(np.isfinite(d), gt['inst'][np.minimum(j, len(gt['inst']) - 1)], -1).astype(np.int32), d


def goal_table(scene, split='train'):
    """official goals_by_category object_id -> GOAL_CATS index (s1_prepare_clouds_v1._table)."""
    import gzip
    cf = R / f'objectnav_hm3d_v2/data/datasets/objectnav_hm3d_v2/{split}/content/{scene}.json.gz'
    content = json.loads(gzip.open(cf, 'rt').read()); table = {}
    for key, goals in content['goals_by_category'].items():
        cat = key.split('.basis.glb_', 1)[1]
        if cat in GOAL_CATS:
            for goal in goals:
                table[int(goal['object_id'])] = GOAL_CATS.index(cat)
    return table
