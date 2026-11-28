"""Negative controls for the replay checks (smoke only; habitat39 env, 1 GPU): the unperturbed replay must pass and each
injected protocol error must be caught by a hard check.  Writes smoke/negctl_v2.json.
  control      unperturbed
  skip_turn    the first turn_left of the navigation phase is not executed (e.g. a dropped decision_spin turn)
  shipped_nav  navmesh NOT re-baked (v1 bug: shipped r0.10/h1.5/cell0.2 navmesh) while the fingerprint check is bypassed
  clipped      depth/semantic/rgb sensors created with near 0.5 / far 5.0 (v1 bug: clip planes from depth_range_m)
"""
import argparse
import json

import gt_replay_common_v2 as G

SMOKE = str(G.CAP / 'runs/smoke_cap_g4/rollout/records_*.jsonl')
IDENT = '704ea6b3d233c720383f320b208076d726458d3ef0a4a2013729347aeb49a609'


def run(cap, a, name):
    import habitat_sim as h
    orig_make, orig_rebake, orig_spec = G.make_sim, G.rebake, h.CameraSensorSpec
    try:
        if name == 'skip_turn':
            def make_skip(*x, **k):
                sim, hw = orig_make(*x, **k)
                real, st = sim.step, {'n': 0}

                def step(act, *y, **kk):
                    if act == 'turn_left':
                        st['n'] += 1
                        if st['n'] == 1:
                            return sim.get_sensor_observations()
                    return real(act, *y, **kk)
                sim.step = step
                return sim, hw
            G.make_sim = make_skip
        elif name == 'shipped_nav':
            G.rebake = lambda sim, scene: dict(cap.expected_fp[scene], loaded_before=None)
        elif name == 'clipped':
            def clipped():
                s = orig_spec()
                s.near, s.far = 0.5, 5.0
                return s
            h.CameraSensorSpec = clipped
        audit = G.replay_episode(cap, IDENT, a)
        return dict(detected=False, dtg_max_err=audit['dtg_max_err'], ref_pose_max_err=audit['ref_pose_max_err'])
    except G.ReplayMismatch as e:
        return dict(detected=True, message=str(e)[:300])
    finally:
        G.make_sim, G.rebake, h.CameraSensorSpec = orig_make, orig_rebake, orig_spec


def main():
    a = G.add_common_args(argparse.ArgumentParser()).parse_args(['--out', str(G.PKG / 'smoke'), '--records-glob', SMOKE])
    G.guard_out(a.out)
    cap = G.Capture(a.records_glob)
    res = {n: run(cap, a, n) for n in ('control', 'skip_turn', 'shipped_nav', 'clipped')}
    res['all_ok'] = (not res['control']['detected']) and all(res[n]['detected'] for n in ('skip_turn', 'shipped_nav', 'clipped'))
    json.dump(res, open(G.PKG / 'smoke/negctl_v2.json', 'w'), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
