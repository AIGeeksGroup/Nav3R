"""Independent evaluation-side semantic sensor alignment; never imported by policy."""
import os, json, gzip, shutil, sys
from pathlib import Path
import numpy as np

R=Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime')
N=R/'publication/physbench_understanding_long_history_v2_20260915_r1'
A=R/'publication/physbench_understanding_semantic36_4h_20260914/assets/authorized_20260914T092259Z/extracted'
S=N/'assets/evaluation_scene_root'

def prepare():
    S.mkdir(parents=True,exist_ok=True)
    verification=json.loads((A.parent/'download_verification.json').read_text())
    for row in verification['coverage']:
        scene=row['scene_id']; glb=Path(row['semantic_glb'][0]); folder=S/glb.parent.name
        folder.mkdir(exist_ok=True)
        original=list((R/'habitat/data/scene_datasets/hm3d/val').glob(f'*-{scene}/{scene}.basis.glb'))
        assert len(original)==1, (scene,original)
        for source in (original[0], original[0].with_name(scene+'.basis.navmesh'), glb, Path(row['semantic_txt'][0])):
            assert source.is_file(), source
            dest=folder/source.name
            if not dest.exists(): dest.symlink_to(source)
            assert dest.resolve()==source.resolve()
    config=S/'hm3d_annotated_val_basis.scene_dataset_config.json'
    if not config.exists(): shutil.copyfile(A/config.name,config)
    return config

def make(scene, config=None, semantic=False):
    import habitat_sim as h
    cfg=h.SimulatorConfiguration(); cfg.scene_id=str(scene); cfg.gpu_device_id=0
    cfg.enable_physics=False; cfg.allow_sliding=False
    if config: cfg.scene_dataset_config_file=str(config)
    specs=[]
    for name,typ in [('rgb',h.SensorType.COLOR),('depth',h.SensorType.DEPTH)]+([('semantic',h.SensorType.SEMANTIC)] if semantic else []):
        s=h.CameraSensorSpec(); s.uuid=name; s.sensor_type=typ; s.sensor_subtype=h.SensorSubType.PINHOLE
        s.resolution=[640,360]; s.position=[0.0,1.31,0.0]; s.hfov=42.0
        if name=='depth': s.near=.5; s.far=5.; s.normalize_depth=False
        specs.append(s)
    agent=h.agent.AgentConfiguration(); agent.sensor_specifications=specs
    return h.Simulator(h.Configuration(cfg,[agent]))

def main():
    import habitat_sim as h
    from habitat_sim.utils.common import quat_from_coeffs
    config=prepare()
    selection=json.loads((N/'overlay_formal/selection36.json').read_text())['episodes']
    row=selection[0]
    data=json.loads(gzip.open(row['content_path'],'rt').read())
    ep=data['episodes'][row['episode_index']]
    assert str(ep['episode_id'])==row['episode_id']
    orig=next((R/'habitat/data/scene_datasets/hm3d/val').glob(f"*-{row['scene_id']}/{row['scene_id']}.basis.glb"))
    linked=S/orig.parent.name/orig.name
    state=h.AgentState(); state.position=np.array(ep['start_position']); state.rotation=quat_from_coeffs(ep['start_rotation'])
    observations=[]; objects=[]
    for scene,cfg,sem in [(orig,None,False),(linked,config,True)]:
        sim=make(scene,cfg,sem); sim.initialize_agent(0,state)
        observations.append(sim.get_sensor_observations())
        if sem:
            for obj in sim.semantic_scene.objects:
                if obj is not None: objects.append(dict(id=obj.id,semantic_id=obj.semantic_id,category=obj.category.name()))
        sim.close()
    base,gt=observations
    result=dict(scene=row['scene_id'],rgb_equal=bool(np.array_equal(base['rgb'],gt['rgb'])),
        depth_equal=bool(np.array_equal(base['depth'],gt['depth'])),
        depth_max_abs_delta=float(np.max(np.abs(base['depth']-gt['depth']))),
        semantic_unique_count=int(len(np.unique(gt['semantic']))),objects_count=len(objects),
        semantic_id_sample=np.unique(gt['semantic'])[:20].tolist(),objects_sample=objects[:10])
    result['passed']=result['rgb_equal'] and result['depth_equal'] and result['semantic_unique_count']>1 and bool(objects)
    (N/'semantic_sensor_alignment_probe.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)
    if not result['passed']: sys.exit(2)

if __name__=='__main__':main()
