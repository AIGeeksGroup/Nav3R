"""Read-only source audit; outputs only in this new experiment package."""
import argparse
import hashlib
import json
import time
import traceback
from pathlib import Path


def box_iou(a, b):
    # Each box is [cx,cy,cz,sx,sy,sz], Habitat WORLD coordinates.
    if len(a) != 6 or len(b) != 6:
        raise ValueError('expected center + size')
    import math
    if not all(math.isfinite(v) for v in list(a) + list(b)):
        raise ValueError('nonfinite box')
    if any(v <= 0 for v in list(a[3:]) + list(b[3:])):
        raise ValueError('nonpositive extent')
    inter = 1.0
    va = vb = 1.0
    for k in range(3):
        inter *= max(0.0, min(a[k]+a[k+3]/2, b[k]+b[k+3]/2) - max(a[k]-a[k+3]/2, b[k]-b[k+3]/2))
        va *= a[k+3]
        vb *= b[k+3]
    return inter / (va + vb - inter)


def unit_tests():
    a = [0., 0., 0., 2., 2., 2.]
    assert box_iou(a, a) == 1
    assert box_iou(a, [3., 0., 0., 2., 2., 2.]) == 0
    assert box_iou(a, [2., 0., 0., 2., 2., 2.]) == 0
    assert box_iou(a, [0., 0., 0., 1., 1., 1.]) == .125
    assert abs(box_iou(a, [1., 0., 0., 2., 2., 2.])-1/3) < 1e-12
    try:
        box_iou(a, [0., 0., 0., 0., 2., 2.])
    except ValueError:
        pass
    else:
        raise AssertionError('degenerate box silently accepted')
    return {'box_tests_passed': 6}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runtime', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--semantic-renderer', action='store_true')
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    status = {'stage': 'running_input_smoke', 'started': time.time()}
    def save():
        (out/'smoke_status.json').write_text(json.dumps(status, indent=2))
    save()
    try:
        status.update(unit_tests())
        pub = Path(args.runtime)/'publication'
        source = pub/'bare_redo_und_readout_20261007_r1'
        rows = [json.loads(x) for x in (source/'runs/r5_v1_2/readout_rows.jsonl').read_text().splitlines() if x.strip()]
        keys = [(r['identity'], r['decision']) for r in rows]
        assert len(keys) == len(set(keys)), 'duplicate same-state rows'
        panel = {k: len({r[k] for r in rows}) for k in ('identity', 'scene', 'category')}
        status.update(panel=panel, states=len(rows))
        comp = json.loads((source/'components.json').read_text())
        for name in ('backbone_state', 'pointsem_checkpoint', 'verifier_checkpoint', 'calibration_json'):
            pin = comp['p1'][name]
            assert hashlib.sha256(Path(pin['path']).read_bytes()).hexdigest() == pin['sha256'], name
        status['weight_pins_passed'] = True
        # No renderer/sensors: GT semantic metadata only. Never use partial observed
        # point-cloud bounds as a substitute for full annotated object boxes.
        import habitat_sim as h
        assets = pub/'physbench_understanding_long_history_v2_20260915_r1/assets/evaluation_scene_root'
        scene = sorted({r['scene'] for r in rows})[0]
        files = list(assets.glob('*/'+scene+'.basis.glb'))
        assert len(files) == 1, (scene, files)
        cfg = h.SimulatorConfiguration()
        cfg.scene_id = str(files[0])
        cfg.scene_dataset_config_file = str(assets/'hm3d_annotated_val_basis.scene_dataset_config.json')
        cfg.enable_physics = False
        cfg.create_renderer = args.semantic_renderer
        cfg.load_semantic_mesh = args.semantic_renderer
        ac = h.agent.AgentConfiguration()
        ac.sensor_specifications = []
        if args.semantic_renderer:
            sensor = h.CameraSensorSpec()
            sensor.uuid = 'semantic'
            sensor.sensor_type = h.SensorType.SEMANTIC
            sensor.resolution = [1, 1]
            ac.sensor_specifications = [sensor]
        sim = h.Simulator(h.Configuration(cfg, [ac]))
        try:
            cc = sim.build_semantic_CC_objects() if args.semantic_renderer else {}
            status['full_mesh_components'] = sum(len(v) for v in cc.values())
            mesh_bounds = {}
            for group in cc.values():
                for component in group:
                    sid = int(component.semantic_id)
                    bounds = component.aabb
                    lo, hi = list(bounds.min), list(bounds.max)
                    if sid not in mesh_bounds:
                        mesh_bounds[sid] = [lo, hi]
                    else:
                        mesh_bounds[sid] = [[min(x,y) for x,y in zip(lo,mesh_bounds[sid][0])], [max(x,y) for x,y in zip(hi,mesh_bounds[sid][1])]]
            objects = []
            missing_geometry = []
            for o in sim.semantic_scene.objects:
                if o is None:
                    continue
                center_value = o.aabb.center
                size_value = o.aabb.size
                center = [float(x) for x in (center_value() if callable(center_value) else center_value)]
                size = [float(x) for x in (size_value() if callable(size_value) else size_value)]
                if int(o.semantic_id) == 0 and o.category.name() == 'Unknown':
                    continue
                if int(o.semantic_id) in mesh_bounds:
                    lo, hi = mesh_bounds[int(o.semantic_id)]
                    center = [(x+y)/2 for x,y in zip(lo,hi)]
                    size = [y-x for x,y in zip(lo,hi)]
                if not all(x > 0 for x in size):
                    missing_geometry.append({'semantic_id': int(o.semantic_id), 'category': o.category.name(), 'size': size})
                    continue
                box_iou(center+size, center+size)
                objects.append({'semantic_id': int(o.semantic_id), 'category': o.category.name(), 'box_world': center+size})
            assert len(objects) > 0, 'full semantic bounds unavailable'
            assert len({o['semantic_id'] for o in objects}) == len(objects)
            (out/'gt_scene_smoke.json').write_text(json.dumps({'scene': scene, 'objects': objects, 'missing_geometry': missing_geometry, 'source': 'full_semantic_mesh_CC_union'}, indent=2))
            status.update(gt_scene=scene, gt_objects=len(objects), gt_missing_geometry=missing_geometry, gt_full_boxes_passed=True)
            # This is extraction feasibility, not the formal GT completeness gate.
            # Every target ID must later be cross-checked; no silent exclusions.
        finally:
            sim.close()
        status['stage'] = 'input_smoke_passed_ready_replay'
    except Exception:
        status.update(stage='blocked_input_smoke', error=traceback.format_exc())
    status['finished'] = time.time()
    save()
    print(json.dumps(status), flush=True)
    if status['stage'].startswith('blocked'):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
