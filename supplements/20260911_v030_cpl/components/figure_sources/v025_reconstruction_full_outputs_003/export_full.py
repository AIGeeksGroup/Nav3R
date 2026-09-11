"""Read existing evaluator; instrument only its in-memory source; export one scene.

Must run inside the launcher's OS read-only-root sandbox. No original file edited.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
import time

RUN = Path(__file__).resolve().parent
ROOT = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814')
CODE = ROOT / 'code'
ARCHIVE = ROOT / 'runtime/publication/figure_v015_ccstream3r_compare/cc_stream3r_seeded_input_both_landscape/HM3D'
SCENE = 'hm3d-DoSbsoo4EAg'
WEIGHT_SHA = '68d306536b2652ce9f4a0f70ab59ad8aa221cd989a144147dfe1a33eecfcade1'
NPY_SHA = 'e15fb7739d8b04c053166c0fbf0544e224a7626f4520a83bdd67c7ed34c61f2e'

def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def dump(name, value):
    with open(RUN / name, 'x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)

def main():
    import numpy as np
    import torch
    torch.manual_seed(20260010)
    np.random.seed(20260010)
    original = ARCHIVE / (SCENE + '.npy')
    config = json.loads((ARCHIVE / 'run_config.json').read_text())
    config['output_dir'] = str(RUN / 'evaluator')
    config['device'] = 'cuda:0'  # launcher exposes only physical GPU 7
    for k in ['data_root', 'weights', 'mvsplat_ckpt', 'mvsplat_encoder_cfg']:
        config[k] = str((CODE / config[k]).resolve())
    watched = [CODE/'nav3r/eval/in_domain.py', original, ARCHIVE/'run_config.json',
               Path(config['weights']), Path(config['mvsplat_ckpt'])]
    scene_path = Path(config['data_root'])/'scans_train'/SCENE
    watched += sorted(p for p in scene_path.rglob('*') if p.is_file())
    before = {}
    for p in watched:
        before[str(p)] = {'sha256': digest(p), 'size': p.stat().st_size,
                          'mtime_ns': p.stat().st_mtime_ns}
        print('HASHED', str(p), before[str(p)]['sha256'], flush=True)
    assert before[str(original)]['sha256'] == NPY_SHA
    assert before[config['weights']]['sha256'] == WEIGHT_SHA
    dump('source_manifest_before.json', before)
    class ExportComplete(Exception):
        pass

    def capture(context):
        preds = context['predictions']
        def arr(x):
            return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)
        arrays = {k: arr(v) for k,v in preds.items() if isinstance(v, (torch.Tensor, np.ndarray))}
        required = {'world_points', 'world_points_conf', 'depth', 'depth_conf', 'pose_enc', 'images'}
        assert required <= arrays.keys(), (required, arrays.keys())
        for key in ['depth_hints', 'predicted_extrinsic', 'predicted_intrinsic', 'extrinsic',
                    'intrinsic', 'geometry_poses_c2w', 'gt_poses_c2w', 'supplied_intrinsics',
                    'world_points_from_depth', 'gt_valid', 'gt_depth']:
            if context.get(key) is not None:
                arrays[key] = arr(context[key])
        for key, value in context['save_params'].items():
            arrays['archive_' + key] = value
        for key in required:
            assert np.isfinite(arrays[key]).all(), key
        with open(RUN/'full_predictions.npz', 'xb') as f:
            np.savez_compressed(f, **arrays)
        old = np.load(original, allow_pickle=True).item()
        comparison = {}
        for key, value in context['save_params'].items():
            delta = np.abs(np.asarray(value, dtype=float) - np.asarray(old[key], dtype=float))
            comparison[key] = {'shape': list(np.shape(value)), 'exact_equal': bool(np.array_equal(value, old[key])),
                               'max_abs_diff': float(delta.max()), 'mean_abs_diff': float(delta.mean())}
        assert comparison['images_all']['exact_equal'], 'Preprocessed RGB differs from archived sequence'
        labels = [v['label'] for v in context['batch']]
        dump('export_manifest.json', {
            'scene': SCENE, 'split': 'illustrative training scene, not held-out evaluation',
            'seed': 20260010, 'mode': config['mode'], 'geometry_camera_policy': config['geometry_camera_policy'],
            'input_labels': labels, 'fields': {k: {'shape': list(v.shape), 'dtype': str(v.dtype)} for k,v in arrays.items()},
            'old_archive_comparison': comparison, 'weights_sha256': WEIGHT_SHA,
            'full_predictions_sha256': digest(RUN/'full_predictions.npz'),
            'interpretation': 'Five-frame causal decoder with the original fixed offline MVSplat clip prior. Two/five panels are cumulative subsets, not separately inferred online prefixes.',
            'global_head': 'world_points and world_points_conf are direct model outputs; no substitutions from depth.',
            'local_head': 'depth and depth_conf are direct model outputs.',
            'restriction': 'OS read-only root; only this fresh run directory is writable; original code executed with an in-memory export hook.',
        })
        print('FULL_OUTPUT_EXPORTED', {k:v.shape for k,v in arrays.items()}, flush=True)
        raise ExportComplete()

    src_path = CODE/'nav3r/eval/in_domain.py'
    src = src_path.read_text()
    anchor = '                np.save(\n                    os.path.join(save_path, f"{scene_id.replace(\'/\', \'_\')}.npy"),'
    assert src.count(anchor) == 1, 'Unexpected evaluator version; refuse to instrument'
    instrumented = src.replace(anchor, '                _figure_capture(locals())\n' + anchor, 1)
    namespace = {'__file__': str(src_path), '__name__': 'isolated_figure_export', '_figure_capture': capture}
    os.chdir(CODE)
    sys.path.insert(0, str(CODE))
    exec(compile(instrumented, str(src_path), 'exec'), namespace)
    namespace['parse_args'] = lambda: argparse.Namespace(**config)
    try:
        namespace['main']()
    except ExportComplete:
        pass
    else:
        raise RuntimeError('Export hook was not reached')
    after = {str(p): {'sha256': digest(p), 'size': p.stat().st_size,
                     'mtime_ns': p.stat().st_mtime_ns} for p in watched}
    dump('source_manifest_after.json', after)
    assert after == before, 'An existing watched input changed during this run'
    dump('completion.json', {'status': 'complete', 'original_inputs_unchanged': True,
                             'watched_files': len(watched), 'finished_unix': time.time()})
    print('COMPLETE: original source, weights, scene files, and archive unchanged', flush=True)

if __name__ == '__main__':
    try:
        main()
    except BaseException as exc:
        import traceback
        dump('failure.json', {'type': type(exc).__name__, 'message': str(exc), 'traceback': traceback.format_exc()})
        raise
