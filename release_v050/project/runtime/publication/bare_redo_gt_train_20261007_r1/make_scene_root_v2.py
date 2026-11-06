"""Build <pkg>/scene_root: per train600 scene a directory of symlinks
   <scene>.basis.glb / <scene>.basis.navmesh  -> objectnav_hm3d_v2/data/scene_datasets/hm3d/train/<dir>/   (render + shipped navmesh)
   <scene>.semantic.glb / <scene>.semantic.txt -> datasets/physbench_hm3d_train_semantics_v02_20260920T075601Z/extracted/<dir>/
plus hm3d_annotated_train_basis.scene_dataset_config.json.  Same layout as bare_train_semantic_labels_20260920_r1/scene_root
(the v1 config is only READ to assert the generated one is content-identical).  Writes only inside this package."""
import json
from pathlib import Path

R = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime')
PKG = Path(__file__).resolve().parent
OUT = PKG / 'scene_root'
HM3D = R / 'objectnav_hm3d_v2/data/scene_datasets/hm3d/train'
SEM = R / 'datasets/physbench_hm3d_train_semantics_v02_20260920T075601Z/extracted'
V1_CONFIG = R / 'publication/bare_train_semantic_labels_20260920_r1/scene_root/hm3d_annotated_train_basis.scene_dataset_config.json'
SEL = R / 'publication/bare_redo_train_capture_20261007_r1/selection_train600.json'


def main():
    scenes = sorted({e['scene_id'] for e in json.load(open(SEL))['episodes']})
    assert len(scenes) == 145, len(scenes)
    OUT.mkdir(exist_ok=False)
    dirs = []
    for s in scenes:
        h = list(HM3D.glob(f'*-{s}'))
        m = list(SEM.glob(f'*-{s}'))
        assert len(h) == 1 and len(m) == 1 and h[0].name == m[0].name, (s, h, m)
        d = OUT / h[0].name
        d.mkdir()
        for src in (h[0] / f'{s}.basis.glb', h[0] / f'{s}.basis.navmesh', m[0] / f'{s}.semantic.glb', m[0] / f'{s}.semantic.txt'):
            assert src.is_file(), src
            (d / src.name).symlink_to(src)
        dirs.append(h[0].name)
    dirs = sorted(dirs)
    cfg ={"stages": {"paths": {".glb": [f"{d}/*.basis.glb" for d in dirs]},
                      "default_attributes": {"shader_type": "flat", "up": [0, 0, 1], "front": [0, 1, 0], "origin": [0, 0, 0],
                                             "semantic_descriptor_filename": "%%CONFIG_NAME_AS_ASSET_FILENAME%%.semantic.txt",
                                             "semantic_asset": "%%CONFIG_NAME_AS_ASSET_FILENAME%%.semantic.glb", "has_semantic_textures": True}},
           "objects": {}, "light_setups": {},
           "scene_instances": {"default_attributes": {"default_lighting": "no_lights"}, "paths": {".json": [f"{d}/*.basis.scene_instance.json" for d in dirs]}}}
    assert cfg == json.load(open(V1_CONFIG)), 'generated config differs from the v1 config'
    (OUT / 'hm3d_annotated_train_basis.scene_dataset_config.json').write_text(json.dumps(cfg, indent=2) + '\n')
    print('scene_root', OUT, 'scenes', len(dirs))


if __name__ == '__main__':
    main()
