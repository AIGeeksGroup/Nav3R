"""CPU-only test inventory and selected-frame read test, without model inference."""
import json
import os
import time
import run_historical_binary as setup
from nav3r.eval.in_domain import HM3DForEval
from nav3r.eval.out_of_domain_mv_recon import get_args_parser,_load_external_manifest,_build_datasets,_validate_external_inventory

started=time.monotonic()
out=setup.BASE/'evaluator_data_preflight.json'
assert not out.exists()
assert not os.environ.get('CUDA_VISIBLE_DEVICES','')
os.chdir(setup.BASE/'original_archive_extracted')
parser=get_args_parser()
a=parser.parse_args(['--weights','NOT_LOADED_CPU_PREFLIGHT','--output_dir','NOT_CREATED_CPU_PREFLIGHT',
                    '--external_manifest',str(setup.BASE/'nav3r_external_blind_v1.json'),
                    '--root_7scenes',str(setup.BASE/'original_archive_extracted/data/7scenes'),
                    '--root_nrgbd',str(setup.BASE/'original_archive_extracted/data/neural_rgbd')])
manifest=_load_external_manifest(a.external_manifest)
external=_build_datasets(a,(518,392),manifest)
_validate_external_inventory(manifest,external)
datasets={'HM3D':HM3DForEval(split='test',ROOT=str(setup.BASE/'training_data/processed_hm3d'),
                          resolution=(518,392),kf_every=1,max_views=8,
                          scene_list_file=str(setup.BASE/'hm3d_nav3r_v1_test.txt')),**external}
rows=[]
for name,ds in datasets.items():
    for i in range(len(ds)):
        views=ds[i]
        expected=8 if name=='HM3D' else len(manifest['datasets'][name]['sequences'][ds.scene_list[i]]['selected_indices'])
        assert len(views)==expected,(name,ds.scene_list[i],len(views),expected)
        rows.append({'dataset':name,'scene':ds.scene_list[i],'views':len(views),
                     'labels':[v['label'] for v in views],
                     'rgb_shapes':[list(v['img'].shape) for v in views],
                     'depth_shapes':[list(v['depthmap'].shape) for v in views]})
    print(json.dumps({'dataset':name,'sequences':len(ds),'status':'all_selected_frames_read'}),flush=True)
receipt={'passed':True,'gpu_used':False,'model_loaded':False,'elapsed_seconds':time.monotonic()-started,
         'dataset_counts':{n:len(ds) for n,ds in datasets.items()},'selected_frames':sum(r['views'] for r in rows),'rows':rows}
out.write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps({k:v for k,v in receipt.items() if k!='rows'},indent=2))
