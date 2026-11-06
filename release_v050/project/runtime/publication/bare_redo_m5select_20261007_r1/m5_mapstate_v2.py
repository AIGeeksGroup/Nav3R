"""build-m5: rollback-aware map replay for the FULL 12-policy grid, without copying merge code.

GridMapState subclasses build-p1's p1v2_common.MapState (sha-pinned, IMPORTED): its merge_recorded / sync_decision /
_snapshot / _rollback (transactional rollback of merges the worker later rejected; hard error on a rollback at the cap) and
its merge for kinds lru / protect (verbatim mh_replay_v3) are used unchanged.  The remaining kinds of the preregistered grid
(nearest, hybrid, twotier, range) call mh_replay_v3.MapState.merge / _coarse_merge / package (sha-pinned, imported, called
unbound on this object: identical attribute names).  Additions here are bookkeeping only:
  * the coarse tier (M4) is not part of p1v2's snapshot; a rolled-back merge can only change it when the fine map evicted,
    i.e. at the cap, which p1v2 already turns into a hard error -- asserted (identity of the coarse dict) in _rollback;
  * M6 (range filter before the merge): count accepted merges after which the filtered map holds < 128 points, i.e. merges
    the in-loop worker would certainly have rejected for M6 (128-voxel preflight; output voxels <= points) -- a lower bound of
    the inflow's counterfactual divergence for M6, reported (the inflow records the bare/M0 accept-reject sequence).
"""
import sys
from pathlib import Path
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import m5_common_v2 as M  # noqa: E402

C = M.load_pinned('p1v2_common')      # build-p1 rollback-aware MapState + deployed constants
V3 = M.load_pinned('mh_replay_v3')     # reference replay (kinds nearest / hybrid / twotier / range)
assert V3.POLICIES == M.GRID_LITERAL, 'mh_replay_v3.POLICIES differs from the preregistered grid'
assert C.VOXEL == V3.VOXEL == 0.03 and C.OFF == V3.OFF
KINDS = ('lru', 'protect', 'nearest', 'hybrid', 'twotier', 'range')
PREFLIGHT_MIN_POINTS = 128


class GridMapState(C.MapState):
    _coarse_merge = V3.MapState._coarse_merge

    def __init__(self, spec):
        spec = dict(spec); kind = spec['kind']; assert kind in KINDS, kind
        super().__init__(dict(spec, kind=kind if kind in ('lru', 'protect') else 'lru'))   # p1v2 asserts lru/protect
        self.spec = spec; self.kind = kind
        self.coarse = dict(points=np.empty((0, 3), np.float32), colors=np.empty((0, 3), np.uint8), conf=np.empty((0,), np.float32),
                           obs=np.empty((0,), np.float32), last=np.empty((0,), np.int64))
        self._coarse_snap = None; self._last_tiny = False; self.m6_tiny_accepted = 0

    def merge(self, points, colors, conf, pose):
        if self.kind in ('lru', 'protect'):
            C.MapState.merge(self, points, colors, conf, pose)
        else:
            V3.MapState.merge(self, points, colors, conf, pose)
        if self.kind == 'range':
            self._last_tiny = len(self.points) < PREFLIGHT_MIN_POINTS; self.m6_tiny_accepted += int(self._last_tiny)

    def _snapshot(self):
        self._coarse_snap = self.coarse
        return super()._snapshot()

    def _rollback(self, where):
        coarse_before = self._coarse_snap
        super()._rollback(where)
        if self.coarse is not coarse_before:
            raise RuntimeError(f'rolled-back merge changed the coarse tier ({where})')
        if self._last_tiny:
            self.m6_tiny_accepted -= 1; self._last_tiny = False

    def package_with_coarse(self):
        """(package, n_coarse): fine map (+ M4 coarse points not covered by the fine map, mh_replay_v3.MapState.package)."""
        if self.kind == 'twotier':
            return V3.MapState.package(self)
        return C.MapState.package(self), 0

    def ptv3_max_points(self):
        """PTv3 max_points = total policy capacity (mh_replay_v3 / mh_policy_patch: cap + coarse_cap, no extra thinning)."""
        return int(self.spec['cap']) + int(self.spec.get('coarse_cap', 0))
