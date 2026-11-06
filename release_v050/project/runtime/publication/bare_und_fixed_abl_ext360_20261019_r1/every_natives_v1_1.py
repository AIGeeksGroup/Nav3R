"""EVERY arm, read-out v1.1 (2026-10-19, lead decision after und_every_chunk0004_g7): MTU3D natives of the every_observation
re-capture vs the ORIGINAL capture's head cache are a recorded DIAGNOSTIC, never an error.  The read-out always feeds the ORIGINAL
natives to P1 and writes them to the rows (as v1), so the comparison only documents GPU nondeterminism of MTU3D on the re-capture.
diagnose(z, hc) -> dict(shapes_equal, real_mask_equal, candidate_set_identical, max_abs_diff{key: float | None (shape differs)},
                         baseline_answer_identical (argmax ground logit over real objects; None if no real object / shapes differ),
                         within_v1_tolerance)."""
import numpy as np

KEYS = ('query_locs_mtu3d', 'real_obj_mask', 'baseline_ground_logits', 'baseline_decision_logits')
V1_TOL = {'query_locs_mtu3d': 1e-4, 'baseline_ground_logits': 1e-3, 'baseline_decision_logits': 1e-3}  # = replay_abl.EVERY_TOL (v1 gate)


def diagnose(z, hc):
    shapes = {k: list(np.asarray(z[k]).shape) == list(np.asarray(hc[k]).shape) for k in KEYS}
    ra, rb = np.asarray(z['real_obj_mask'], bool), np.asarray(hc['real_obj_mask'], bool)
    mask_eq = bool(shapes['real_obj_mask'] and np.array_equal(ra, rb))
    diff = {}
    for k in KEYS:
        if k == 'real_obj_mask':
            continue
        a, b = np.asarray(z[k], np.float64), np.asarray(hc[k], np.float64)
        diff[k] = (float(np.max(np.abs(a - b))) if a.size else 0.0) if shapes[k] else None
    ans = None
    if shapes['real_obj_mask'] and shapes['baseline_ground_logits'] and ra.any() and rb.any():
        ga, gb = np.asarray(z['baseline_ground_logits'], np.float64), np.asarray(hc['baseline_ground_logits'], np.float64)
        ans = int(np.argmax(np.where(ra, ga, -np.inf))) == int(np.argmax(np.where(rb, gb, -np.inf)))
    cand = bool(all(shapes.values()) and mask_eq)
    within = bool(cand and ans is not False and all(diff[k] is not None and diff[k] <= V1_TOL[k] for k in V1_TOL))
    return dict(shapes_equal=bool(all(shapes.values())), real_mask_equal=mask_eq, candidate_set_identical=cand, max_abs_diff=diff,
                baseline_answer_identical=ans, within_v1_tolerance=within, role='diagnostic (v1.1): original natives used')
