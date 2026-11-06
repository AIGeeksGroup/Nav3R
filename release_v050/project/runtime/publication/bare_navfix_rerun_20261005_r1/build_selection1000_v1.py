"""Selection for the navmesh-protocol re-run: ALL official HM3D ObjectNav-v2 val episodes, validated on the
dataset-generator navmesh (= MTU3D HabitatSimulator re-bake: r 0.17, h 1.41, climb 0.10, cell 0.05).
Uses the deployed runner's own helpers (collect_official_episodes / episode_identity / canonical_sha /
episode_goal_positions / resolve_scene_assets / geodesic_distance) so identities are byte-compatible with selection983.
Per episode the same audit fields as selection983, computed on the generator navmesh.  Also writes the expected in-loop
navmesh fingerprint per scene (navfix_expected_fp.json) that the scheduler checks against every simulator's audit row.
Usage: build_selection1000_v1.py <package_dir>.  habitat39 env, CPU."""
import importlib.util, json, sys, time
from pathlib import Path
import numpy as np

PKG = Path(sys.argv[1]).resolve()
CFG = json.loads((PKG / 'package_config.json').read_text()) if (PKG / 'package_config.json').exists() else None
R = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime')
CODE = R / 'staging/memory_fix_20260921/code'
SEL983 = R / 'publication/bare_e1_full983_20260918_r1/selection983.json'
DATASET_ROOT = R / 'objectnav_hm3d_v2/data/datasets/objectnav_hm3d_v2'
SCENE_ROOT = R / 'habitat/data/scene_datasets/hm3d'
SETTINGS = {"agent_height": 1.41, "agent_radius": 0.17, "agent_max_climb": 0.1, "cell_height": 0.05}

sys.path[:0] = [str(CODE), str(R.parent / 'code')]
spec = importlib.util.spec_from_file_location('navfix_runner_mod', str(CODE / 'scripts/run_mtu3d_objectnav_ab.py'))
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
habitat_sim = M.habitat_sim


def fingerprint(pf):
    v = np.round(np.array(pf.build_navmesh_vertices(), np.float64), 4)
    v = v[np.lexsort((v[:, 2], v[:, 1], v[:, 0]))]
    import hashlib
    return hashlib.sha256(v.tobytes()).hexdigest()[:16], int(len(v))


def main():
    old = json.loads(SEL983.read_text())
    cands = M.collect_official_episodes(DATASET_ROOT, 'val')
    ids = [c['identity_sha256'] for c in cands]
    old_ids = {e['identity_sha256'] for e in old['episodes']}
    assert len(cands) == 1000 and len(set(ids)) == 1000, len(cands)
    assert old_ids <= set(ids), len(old_ids - set(ids))
    by_scene = {}
    for c in cands:
        by_scene.setdefault(c['scene_id'], []).append(c)
    episodes, fps, stats = [], {}, dict(start_snap_gt_1cm=0, start_hsnap_gt_1e4=0, unreachable=0, geo_match_le_2cm=0)
    for scene_id, cs in by_scene.items():
        scene, navmesh = M.resolve_scene_assets(SCENE_ROOT, scene_id)
        sc = habitat_sim.SimulatorConfiguration(); sc.scene_id = str(scene); sc.create_renderer = False; sc.enable_physics = False
        ag = habitat_sim.agent.AgentConfiguration(); ag.sensor_specifications = []
        sim = habitat_sim.Simulator(habitat_sim.Configuration(sc, [ag]))
        ns = habitat_sim.NavMeshSettings(); ns.set_defaults()
        for k, v in SETTINGS.items():
            setattr(ns, k, v)
        assert sim.recompute_navmesh(sim.pathfinder, ns), scene_id
        pf = sim.pathfinder
        sha, nv = fingerprint(pf); fps[scene.name.split('.')[0]] = dict(sha=sha, n_vert=nv, area=round(float(pf.navigable_area), 3))
        content = M.load_gzip_json(Path(cs[0]['content_path']))
        for c in cs:
            ep = content['episodes'][c['episode_index']]
            goals = M.episode_goal_positions(content, ep)
            start = np.asarray(ep['start_position'], np.float32)
            snapped = np.asarray(pf.snap_point(start), np.float32)
            s3 = float(np.linalg.norm(snapped - start)); sh = M.horizontal_distance(snapped, start)
            g3 = [float(np.linalg.norm(np.asarray(pf.snap_point(np.asarray(g, np.float32)), np.float32) - np.asarray(g, np.float32))) for g in goals]
            gh = [M.horizontal_distance(pf.snap_point(np.asarray(g, np.float32)), g) for g in goals]
            gnav = [bool(pf.is_navigable(np.asarray(g, np.float32))) for g in goals]
            dist = M.geodesic_distance(pf, start, goals)
            stats['start_snap_gt_1cm'] += s3 > 0.01; stats['start_hsnap_gt_1e4'] += sh > 1e-4; stats['unreachable'] += not np.isfinite(dist)
            stats['geo_match_le_2cm'] += bool(np.isfinite(dist) and abs(dist - float(ep['info']['geodesic_distance'])) <= 0.02)
            e = dict(c)
            e.update(runtime_initial_dtg_m_audit=dist, start_navmesh_snap_distance_m_audit=s3, start_navmesh_horizontal_snap_distance_m_audit=sh,
                     goal_navmesh_snap_distance_max_m_audit=max(g3), goal_navmesh_snap_distance_min_m_audit=min(g3),
                     goal_navmesh_horizontal_snap_distance_max_m_audit=max(gh), goal_navmesh_horizontal_snap_distance_min_m_audit=min(gh),
                     official_goal_viewpoint_count_audit=len(goals),
                     navmesh_aligned_official_goal_viewpoint_count_audit=sum(int(n and h <= 1e-4) for n, h in zip(gnav, gh)),
                     in_selection983=c['identity_sha256'] in old_ids)
            episodes.append(e)
        sim.close()
        print(scene_id, len(cs), sha, flush=True)
    assert len(episodes) == 1000
    assert stats['unreachable'] == 0 and stats['start_hsnap_gt_1e4'] == 0, stats
    payload = {k: v for k, v in old.items() if k not in ('episodes', 'selection_sha256')}
    cat = {}
    for e in episodes:
        cat[e['object_category']] = cat.get(e['object_category'], 0) + 1
    sc_counts = {}
    for e in episodes:
        sc_counts[e['scene_id']] = sc_counts.get(e['scene_id'], 0) + 1
    payload.update(schema='nav3r-hm3d-objectnav-selection/v8-all-official-generator-navmesh', episode_count=len(episodes),
                   selection_mode='all_official_val_episodes_valid_on_dataset_generator_navmesh', category_counts=cat, unique_scene_count=len(sc_counts),
                   scene_episode_counts=sc_counts, duplicate_scene_episode_count=len(episodes) - len(sc_counts),
                   evaluation_navmesh_settings=dict(SETTINGS, other='habitat_sim NavMeshSettings.set_defaults()'),
                   evaluation_navmesh_source='re-baked after Simulator creation as in MTU3D common/embodied_utils/simulator.py (HabitatSimulator); '
                                             '= objectnav_hm3d_v2 generator navmesh (bare_navmesh_offset_20261004_r1)',
                   built=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), validity_stats=stats, superseded_selection=str(SEL983), episodes=episodes)
    payload['selection_sha256'] = M.canonical_sha(payload)
    M.write_json(PKG / 'selection1000.json', payload)
    (PKG / 'navfix_expected_fp.json').write_text(json.dumps(fps, indent=1, sort_keys=True))
    print(json.dumps(stats), 'selection_sha256', payload['selection_sha256'])


if __name__ == '__main__':
    main()
