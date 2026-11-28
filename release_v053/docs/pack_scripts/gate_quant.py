"""Quantify how far the restored run's internal floats are from the original traced run."""
import glob, json, sys
R = sys.argv[1]
g = R + '/restore_test/root/runtime/publication/release_gate_r1'; t = R + '/wipe_audit/trace_nav_r1'
rec = lambda d: json.loads(open(glob.glob(d + '/rollout/records_*.jsonl')[0]).readline())
a, b = rec(g), rec(t)
print({k: (a[k], a[k] == b[k]) for k in ('success', 'spl', 'final_dtg_m', 'steps', 'collisions')})
print('actions identical', [s.get('action') for s in a['action_trace']] == [s.get('action') for s in b['action_trace']], len(a['action_trace']))
pa = [s.get('position') or s.get('agent_position') for s in a['action_trace']]; pb = [s.get('position') or s.get('agent_position') for s in b['action_trace']]
print('positions identical', pa == pb, 'present', pa[0] is not None)
m = {}
def walk(x, y, p):
    if isinstance(x, dict) and isinstance(y, dict):
        for k in x.keys() & y.keys(): walk(x[k], y[k], k if k in ('ground_logits','gate_ground_logits','decision_logits','candidate_locs_habitat_world_xyz','candidate_locs_mtu3d_xzy') else p)
    elif isinstance(x, list) and isinstance(y, list):
        for u, v in zip(x, y): walk(u, v, p)
    elif isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool):
        m[p] = max(m.get(p, 0.0), abs(x - y))
walk(a['decision_trace'], b['decision_trace'], 'other')
for k in ('ground_logits', 'gate_ground_logits', 'decision_logits', 'candidate_locs_habitat_world_xyz', 'candidate_locs_mtu3d_xzy'):
    print(k, 'max abs diff', m.get(k))
print('decisions chosen identical', [d.get('selected_index', d.get('target_index')) for d in a['decision_trace']] == [d.get('selected_index', d.get('target_index')) for d in b['decision_trace']])
