"""Full annotated mesh bounds per instance, no observation/score-dependent geometry."""
import json
import time
import traceback
from pathlib import Path
import habitat_sim as h

HERE=Path(__file__).resolve().parent
ASSETS=HERE.parent/'physbench_understanding_long_history_v2_20260915_r1/assets/evaluation_scene_root'


def main():
    panel=json.loads((HERE/'panel.json').read_text())
    out=HERE/'gt_boxes'
    out.mkdir(exist_ok=True)
    status=dict(stage='extracting_full_gt',started=time.time(),completed=0,scenes=36,missing_targets=[])
    def save(): (HERE/'gt_status.json').write_text(json.dumps(status,indent=2))
    save()
    try:
        for scene in sorted({r['scene'] for r in panel}):
            paths=list(ASSETS.glob('*/'+scene+'.basis.glb'))
            assert len(paths)==1
            cfg=h.SimulatorConfiguration();cfg.scene_id=str(paths[0]);cfg.scene_dataset_config_file=str(ASSETS/'hm3d_annotated_val_basis.scene_dataset_config.json')
            cfg.create_renderer=True;cfg.load_semantic_mesh=True;cfg.enable_physics=False
            ac=h.agent.AgentConfiguration();s=h.CameraSensorSpec();s.uuid='semantic';s.sensor_type=h.SensorType.SEMANTIC;s.resolution=[1,1];ac.sensor_specifications=[s]
            sim=h.Simulator(h.Configuration(cfg,[ac]))
            try:
                bounds={}
                for group in sim.build_semantic_CC_objects().values():
                    for o in group:
                        sid=int(o.semantic_id);lo=list(o.aabb.min);hi=list(o.aabb.max)
                        if sid in bounds:
                            lo=[min(x,y) for x,y in zip(lo,bounds[sid][0])];hi=[max(x,y) for x,y in zip(hi,bounds[sid][1])]
                        bounds[sid]=[lo,hi]
                objects={}
                for o in sim.semantic_scene.objects:
                    if o is None:continue
                    sid=int(o.semantic_id)
                    if sid not in bounds:continue
                    lo,hi=bounds[sid];size=[float(y-x) for x,y in zip(lo,hi)]
                    if not all(x>0 for x in size):continue
                    objects[str(sid)]=dict(category=o.category.name(),center=[float((x+y)/2) for x,y in zip(lo,hi)],size=size)
                required={t for r in panel if r['scene']==scene for t in r['target_ids']}
                missing=sorted(required-{int(x) for x in objects})
                if missing:status['missing_targets'].append(dict(scene=scene,ids=missing))
                (out/f'{scene}.json').write_text(json.dumps(dict(scene=scene,source='full_semantic_mesh_CC_union',objects=objects,required_target_ids=sorted(required),missing_targets=missing),indent=1))
                status['completed']+=1;save()
                print(json.dumps(dict(scene=scene,objects=len(objects),missing_targets=missing)),flush=True)
            finally:sim.close()
        status['stage']='gt_complete_ready_evaluator' if not status['missing_targets'] else 'blocked_missing_target_geometry'
    except Exception:status.update(stage='blocked_gt_extraction',error=traceback.format_exc())
    status['finished']=time.time();save()
    if status['stage'].startswith('blocked'):raise SystemExit(1)


if __name__=='__main__':main()
