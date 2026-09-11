"""Build additive, no-video evidence on the research server, never on a laptop.

Reads existing assets only. Refuses an existing output directory. No model or
experimental parameter is modified. This script does not download any dataset.
"""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile
import numpy as np


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    old = a.root / 'runtime/publication/nav3r_v030_supplement_20260911'
    assets = old / 'local_assets/paper/icra2027'
    e4 = a.root / 'runtime/publication/icra2027_v011_new_experiments_20260831/remote_assets/e4'
    files = {}

    def add(group, source, name):
        source = Path(source)
        assert source.is_file(), source
        assert source.suffix.lower() not in {'.mp4', '.mov', '.avi', '.webm'}
        assert not name.startswith('/') and '..' not in Path(name).parts
        assert name not in files, name
        files[name] = (group, source)

    teaser = assets / 'teaser_stream3r_20260906/scene_reselect_v09'
    for sub in ('bundles/livingroom_source', 'calibrated_data'):
        for p in sorted((teaser / sub).rglob('*')):
            if p.is_file() and p.suffix.lower() in {'.npz', '.json', '.png', '.jpg'}:
                add('static_figures', p, 'figures/teaser_stream3r_20260906/scene_reselect_v09/' + p.relative_to(teaser).as_posix())
    for name in ('selection.json', 'style.json', 'framing_hulls.npz'):
        add('static_figures', teaser / name, 'figures/teaser_stream3r_20260906/scene_reselect_v09/' + name)
    fig2 = assets / 'figure_candidates/v025_reconstruction_full_outputs_003/remote_outputs'
    assert sha(fig2 / 'full_predictions.npz') == '2498873affe033a471d2067f532c9ced5e8c9bc496d46cd7573204061ce9847a'
    for p in sorted(fig2.iterdir()):
        if p.is_file() and p.suffix in {'.npz', '.json'}:
            add('static_figures', p, 'figures/figure_candidates/v025_reconstruction_full_outputs_003/remote_outputs/' + p.name)
    fig3 = assets / 'figure_candidates/v030_fig3_densecase_20260908'
    case = 'case_04_chair_mL8ThkuaVTM'
    for name in ('shortlist.json',):
        add('static_figures', fig3 / name, 'figures/figure_candidates/v030_fig3_densecase_20260908/' + name)
    for name in ('source_record.json', 'reconstruction_audit.json', 'clouds/0042.npz', 'observations/0035.npz', 'observations/0042.npz'):
        rel = 'source/' + case + '/' + name
        add('static_figures', fig3 / rel, 'figures/figure_candidates/v030_fig3_densecase_20260908/' + rel)

    hm = e4 / 'data/processed_hm3d'
    transfer = json.loads((e4 / 'data/processed_hm3d_transfer_manifest.json').read_text())
    transfer_hash = {f['path']: f['sha256'] for f in transfer['files']}
    hm_rows = []
    for scene in sorted((hm / 'scans_test').iterdir()):
        if not scene.is_dir():
            continue
        meta = scene / 'new_scene_metadata.npz'
        names = [str(x) for x in np.load(meta, allow_pickle=True)['images'].tolist()] if meta.is_file() else sorted(p.stem for p in (scene / 'color').glob('*.jpg'))
        selected = [names[int(i)] for i in np.rint(np.linspace(0, len(names)-1, 8)).astype(int)] if len(names) > 8 else names
        selected_files = [scene / sub / (n + ext) for n in selected for sub, ext in [('color', '.jpg'), ('depth', '.png'), ('cam', '.npz')]]
        missing = [str(p.relative_to(hm)) for p in selected_files if not p.is_file()]
        hm_rows.append({'scene': scene.name, 'selection_source': 'new_scene_metadata.images' if meta.is_file() else 'sorted_color_stems',
                        'available_sequence_length': len(names), 'selected_basenames_max_views8_kf1': selected, 'missing_selected_files': missing})
    for p in sorted(hm.rglob('*')):
        if p.is_file():
            rel = p.relative_to(hm).as_posix()
            assert sha(p) == transfer_hash[rel], p
            add('reconstruction_test_inputs', p, 'reconstruction/processed_hm3d/' + rel)
    # Keep provenance hashes without republishing machine login/host metadata.
    contract = {'schema': 'nav3r-reconstruction-input-contract/v1', 'status': 'partial_not_full_table_ii_input', 'origin': 'previously transferred legacy processed_hm3d; no legacy host accessed during this repair',
                'transfer_manifest_sha256': sha(e4 / 'data/processed_hm3d_transfer_manifest.json'),
                'historical_transfer_files_verified': len(transfer_hash), 'scene_rows': hm_rows,
                'full_63_scene_training_collection_included': False,
                'table_ii_exact_historical_selection_requires_metric_label_comparison': True}
    (a.output / 'reconstruction_input_contract.json').write_text(json.dumps(contract, indent=2) + '\n')
    add('reconstruction_test_inputs', a.output / 'reconstruction_input_contract.json', 'contracts/reconstruction_input_contract.json')
    add('reconstruction_test_inputs', e4 / 'external_data_inventory_audit.json', 'contracts/external_data_inventory_audit.json')

    capture = a.root / 'runtime/objectnav_hm3d_v2/online_candidate_v49_rotation_reset_official600_15way_20260817'
    for name in ('train_selection30.json', 'wrong_scene_bank_safe.jsonl', 'wrong_scene_bank_report.json', 'teacher_merge_report.json'):
        add('cache_regeneration', capture / name, 'cache_regeneration/v49/' + name)
    for p in sorted(capture.glob('shard*/provenance_*.json')):
        add('cache_regeneration', p, 'cache_regeneration/v49/' + p.relative_to(capture).as_posix())
    for pattern in ('shard*/records_*.jsonl', 'shard*/teacher_labels.jsonl'):
        for p in sorted(capture.glob(pattern)):
            add('cache_regeneration', p, 'cache_regeneration/v49/' + p.relative_to(capture).as_posix())
    smoke = a.root / 'runtime/objectnav_hm3d_v2/v177_bounded_source_capture_smoke_r2_20260822/smoke_report.json'
    add('cache_regeneration', smoke, smoke.relative_to(a.root).as_posix())
    # Historical helpers require this argument even when baseline does not use it.
    for rel in ('runtime/ptv3/candidate_local_v25/seed42/best_adapter.pt',
                'runtime/ptv3/objectnav_v172_onpolicy_trust_smoke_r6_source_panel_seed777_20260821/best_adapter_v172.pt',
                'runtime/ptv3/objectnav_v172_onpolicy_trust_smoke_r6_source_panel_seed777_20260821/training_report.json'):
        add('cache_regeneration', a.root / rel, rel)

    manifest = {'schema': 'nav3r-v030-additive-completion-assets/v1', 'videos_included': False,
                'large_feature_caches_included': False, 'archives': [], 'files': []}
    for group in sorted({g for g, _ in files.values()}):
        archive = a.output / (group + '.tar.gz')
        with tarfile.open(archive, 'w:gz', compresslevel=6) as tf:
            for name, (g, p) in sorted(files.items()):
                if g != group:
                    continue
                tf.add(p, arcname=name, recursive=False)
                manifest['files'].append({'path': name, 'group': group, 'archive': archive.name, 'bytes': p.stat().st_size, 'sha256': sha(p)})
        manifest['archives'].append({'path': archive.name, 'bytes': archive.stat().st_size, 'sha256': sha(archive)})
    (a.output / 'asset_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'archives': manifest['archives'], 'files': len(manifest['files']), 'hm3d': hm_rows}, indent=2), flush=True)


if __name__ == '__main__':
    main()
