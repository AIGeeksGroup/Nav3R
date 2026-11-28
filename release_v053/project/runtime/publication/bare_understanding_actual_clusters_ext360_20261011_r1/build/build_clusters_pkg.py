"""EXT360 actual-cluster package builder (2026-10-11; prereg und_ext_prereg_20261011/PREREG_UND_FIXEDSTATE_EXT360_ZH.md s.4-5).

Run ONCE from bare_understanding_actual_clusters_ext360_20261011_r1/build/:
  1. byte copies (sha256 verified) of replay_actual.py, run_pipeline.py, score_actual.py, audit_and_render.py from
     bare_understanding_actual_clusters_20261011_r1;
  2. string patches, each asserted to match EXACTLY once (listed with old / new text in build/build_manifest_clusters.json):
       - route / selection / panel come from ext_common (wrapper around the unchanged pinned und_readout_common_v1_1);
       - old-sidecar cross-checks removed, replaced by internal checks (ext_common.validate_replay; natives == head cache in
         score_actual; the original "not selected => both arms identical" assertion is kept);
       - hard-coded 180 / 1010 / 661 / 349 / 36-scene counts replaced by counts from the data (+ an explicit scene-count
         assertion, default 36); bootstrap call unchanged (scene multinomial, 10000 draws, seed 42);
       - replay sharded (run_pipeline main rewritten: one --out per shard, merged), outputs asserted inside this package;
       - score_actual --skip-point-sets (validation only).  Metric code is not touched.
  3. checks: compile; forbidden literals absent (old output package name, old panel / sidecar sources, hard-coded counts).
ext_common.py / make_panel.py / compare_*.py / validate_*.py are new files (not copies)."""
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

PUB = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication')
SRC = PUB / 'bare_understanding_actual_clusters_20261011_r1'
DST = PUB / 'bare_understanding_actual_clusters_ext360_20261011_r1'
COPY = ['replay_actual.py', 'run_pipeline.py', 'score_actual.py', 'audit_and_render.py']
EXPECT_SRC_SHA = {'replay_actual.py': 'b6c0f1cc8ef49eb4986503e6b33bf426a80911275c96329c54d11fa2ac11c5b8',
                  'run_pipeline.py': '11be23d7ddbc17a17b9e0980114a89be9c66e670ddd04a9aa44ecb0cfebdb804',
                  'score_actual.py': '2b73d077e24c76c1a1aba042f9e3e5c950782e568644c9807e4664269d845a69',
                  'audit_and_render.py': 'c691e2fb98245e1d0da5740e38a4ece222d079157caae64721eb3b03b7b2b865'}
NOTE = 'EXT360 copy (2026-10-11) of the original 2026-10-11 actual-clusters package file {name}; string patches listed in build/build_manifest_clusters.json.\n'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def patches(here):
    rp_main_new = (here / 'run_pipeline_main_ext360.txt').read_text()
    return {
        'replay_actual.py': [
            ('docstring', '"""SHA-pinned original deployment with cluster membership export only."""',
             '"""' + NOTE.format(name='replay_actual.py') + 'Route / selection via ext_common.use_route (--route), panel via --panel, shardable (--shard/--nshards pass through to R4,\none --out per shard).  SHA-pinned original deployment with cluster membership export only."""'),
            ('import ext_common', "H=Path(__file__).resolve().parent;P=H.parent\n",
             "H=Path(__file__).resolve().parent;P=H.parent\nsys.path.insert(0,str(H));import ext_common as EXT\n"),
            ('args: route / panel; R4 argv with --runs of the route',
             "ap=argparse.ArgumentParser(add_help=False);ap.add_argument('--out',required=True);args,_=ap.parse_known_args()",
             "ap=argparse.ArgumentParser(add_help=False);ap.add_argument('--out',required=True);ap.add_argument('--route',required=True,choices=sorted(EXT.ROUTES));ap.add_argument('--panel',required=True);args,rest=ap.parse_known_args()\n"
             "    route=EXT.use_route(args.route);assert '--runs' not in rest and '--out' not in rest;sys.argv=[sys.argv[0],'--out',args.out,'--runs',route['runs']]+rest"),
            ('output inside this package', "out=Path(args.out);assert not out.exists();out.mkdir(parents=True);(out/'clusters').mkdir()",
             "out=Path(args.out).resolve();assert H in out.parents,'outputs only inside this package';assert not out.exists();out.mkdir(parents=True);(out/'clusters').mkdir()"),
            ('panel path', "panel=json.loads((H/'panel.json').read_text())", "panel=json.loads(Path(args.panel).read_text())"),
        ],
        'run_pipeline.py': [
            ('docstring', '"""Single-GPU smoke then full replay and point-level scoring; frozen output dirs."""',
             '"""' + NOTE.format(name='run_pipeline.py') + 'GPU5 smoke then SHARDED full replay (one --out per shard, merged), internal validation, point-level scoring; frozen output dirs."""'),
            ('import argparse', 'import hashlib,json,os,subprocess,sys,time,traceback\n', 'import argparse,hashlib,json,os,subprocess,sys,time,traceback\n'),
            ('old panel / sidecar source -> ext_common', "S=P/'bare_understanding_aabb_fix_e1p1_20261009_r1/paired_scoring_r2'\n",
             "sys.path.insert(0,str(H));import ext_common as EXT\n"),
            ('main: sharded replay + internal validation', None, rp_main_new),
        ],
        'score_actual.py': [
            ('docstring', '"""Compare actual native support masks vs actual original selected clusters."""',
             '"""' + NOTE.format(name='score_actual.py') + 'Route / selection / panel via ext_common (--route/--panel); old-sidecar checks replaced by natives == head cache; counts from the data;\n--skip-point-sets for validation.  Metric definitions and bootstrap unchanged.\nCompare actual native support masks vs actual original selected clusters."""'),
            ('import ext_common', 'import und_readout_common_v1_1 as U\n', 'import und_readout_common_v1_1 as U\nsys.path.insert(0,str(H));import ext_common as EXT\n'),
            ('args', "ap.add_argument('--out',required=True);a=ap.parse_args()",
             "ap.add_argument('--out',required=True);ap.add_argument('--route',required=True,choices=sorted(EXT.ROUTES));ap.add_argument('--panel',required=True);ap.add_argument('--expect-scenes',type=int,default=EXT.N_SCENES);ap.add_argument('--skip-point-sets',action='store_true');a=ap.parse_args()"),
            ('output inside this package', "out=Path(a.out);assert not out.exists();out.mkdir();(out/'point_sets').mkdir()",
             "out=Path(a.out).resolve();assert H in out.parents,'outputs only inside this package';assert not out.exists();out.mkdir();(out/'point_sets').mkdir()"),
            ('route / selection / panel', "panel=json.loads((H/'panel.json').read_text());sel,_=U.load_selection();idx=U.route_index(sorted(glob.glob(str(U.ROUTE/'runs/*_chunk*'))),sel)",
             "route=EXT.use_route(a.route);panel=json.loads(Path(a.panel).read_text());sel,_=U.load_selection();idx=U.route_index(sorted(glob.glob(route['runs'])),sel)"),
            ('no old sidecar', ";old={(r['identity'],r['decision']):r for r in M.loadrows(H/'old_deployment.jsonl')}",
             ";assert len(side)==len(M.loadrows(replay/'deployment.jsonl')),'duplicate deployment rows'"),
            ('fallback / native check via head cache',
             "        if r is None:\n            assert not old[k]['readout_point_selected'],'missing selected-cluster state'\n"
             "            r=dict(native_query_locs_mtu3d=old[k]['native_query_locs_mtu3d'],native_real_obj_mask=old[k]['native_real_obj_mask'],native_ground_logits=old[k]['native_ground_logits'],point_selected=False,winner=None,map_sha=None,package_sha=None)\n",
             "        hc=EXT.head_natives(e['pairs'][k[1]]['pair'],k[1])\n"
             "        if r is None:\n"
             "            r=dict(native_query_locs_mtu3d=hc['query_locs_mtu3d'].tolist(),native_real_obj_mask=hc['real_obj_mask'].tolist(),native_ground_logits=hc['baseline_ground_logits'].tolist(),point_selected=False,winner=None,map_sha=None,package_sha=None,native_source='head_cache_no_deployment_row')\n"
             "        else:\n"
             "            assert EXT.natives_equal(r,hc),('deployed native candidate arrays != head cache of the same decision',k)\n"),
            ('optional point sets', "        dest=out/'point_sets'/f'{k[0]}_{k[1]:04d}.npz';np.savez_compressed(dest,",
             "        dest=None if a.skip_point_sets else out/'point_sets'/f'{k[0]}_{k[1]:04d}.npz'\n        if dest is not None:np.savez_compressed(dest,"),
            ('record fields', "point_sets_path=str(dest),point_sets_sha256=M.sha(dest),old_selection_equal=r['point_selected']==old[k]['readout_point_selected'],old_map_equal=r['map_sha']==old[k]['map_sha256'],old_package_equal=r['package_sha']==old[k]['package_sha256'],",
             "point_sets_path=None if dest is None else str(dest),point_sets_sha256=None if dest is None else M.sha(dest),native_source=r.get('native_source','deployment_replay'),map_sha=r['map_sha'],package_sha=r['package_sha'],"),
            ('state count', "assert len(result)==1010 and len({(r['identity'],r['decision']) for r in result})==1010",
             "assert len(result)==len(panel) and len({(r['identity'],r['decision']) for r in result})==len(panel)"),
            ('visible count', "vis=[r for r in result if r['visible']];assert len(vis)==661", "vis=[r for r in result if r['visible']]"),
            ('scene count', "    scenes=sorted({r['scene'] for r in result});counts=",
             "    scenes=sorted({r['scene'] for r in result});assert len(scenes)==a.expect_scenes,(len(scenes),a.expect_scenes);counts="),
            ('summary counts', "summary=dict(states=1010,visible=661,scenes=36,episodes=180,point_selected=sum(r['point_selected'] for r in result),old_selection_differences=sum(not r['old_selection_equal'] for r in result),old_map_differences=sum(not r['old_map_equal'] for r in result),old_package_differences=sum(not r['old_package_equal'] for r in result),radii={})",
             "summary=dict(states=len(result),visible=len(vis),scenes=len(scenes),episodes=len({r['identity'] for r in result}),point_selected=sum(r['point_selected'] for r in result),native_from_head_cache=sum(r['native_source']!='deployment_replay' for r in result),route=route,panel=str(Path(a.panel).resolve()),panel_sha256=M.sha(Path(a.panel)),radii={})"),
            ('no-target count', "dict(states=349,", "dict(states=len(result)-len(vis),"),
        ],
        'audit_and_render.py': [
            ('docstring', '"""Read-only independent score audit and deterministic actual-point figures."""',
             '"""' + NOTE.format(name='audit_and_render.py') + 'Paths via --scores/--replay/--out, counts from the data.  Read-only independent score audit and deterministic actual-point figures."""'),
            ('args / paths', "def main():\n    assert not O.exists();O.mkdir();(O/'figures').mkdir()",
             "def main():\n    global S,O\n"
             "    import argparse;ap=argparse.ArgumentParser();ap.add_argument('--scores',default=str(S));ap.add_argument('--replay',required=True);ap.add_argument('--out',default=str(O));ap.add_argument('--expect-scenes',type=int,default=36);a=ap.parse_args()\n"
             "    S=Path(a.scores);O=Path(a.out).resolve();assert H in O.parents,'outputs only inside this package'\n"
             "    assert not O.exists();O.mkdir();(O/'figures').mkdir()"),
            ('state count', "read_text());assert len(rows)==1010", "read_text());assert len(rows)==summary['states']"),
            ('replay path', "(H/'replay_full_r1/deployment.jsonl')", "(Path(a.replay)/'deployment.jsonl')"),
            ('scene count', "assert len(scenes)==36", "assert len(scenes)==a.expect_scenes"),
            ('bootstrap size from data', "w=rng.multinomial(36,np.ones(36)/36,size=10000)", "w=rng.multinomial(len(scenes),np.ones(len(scenes))/len(scenes),size=10000)"),
            ('audit state count', "audit={'states':1010,", "audit={'states':len(rows),"),
            ('no old map sha', "'map_sha_different':sum(not r['old_map_equal'] for r in rows),'map_sha_different_and_point_selected':sum(not r['old_map_equal'] and r['point_selected'] for r in rows),",
             "'native_from_head_cache':sum(r.get('native_source','deployment_replay')!='deployment_replay' for r in rows),"),
            ('contact sheets', "    for k in range(6):", "    for k in range((len(index)+5)//6):"),
        ],
    }


FORBIDDEN = {
    'replay_actual.py': ["(H/'panel.json')", 'bare_understanding_actual_clusters_20261011_r1'],
    'run_pipeline.py': ['old_deployment', 'paired_scoring_r2', '==180', '1010', 'bare_understanding_actual_clusters_20261011_r1'],
    'score_actual.py': ['old_deployment', 'old[k]', '1010', '661', '349', 'states=36', 'bare_understanding_actual_clusters_20261011_r1'],
    'audit_and_render.py': ['1010', "old_map_equal", 'multinomial(36', 'range(6)', "H/'replay_full_r1", 'bare_understanding_actual_clusters_20261011_r1'],
}


def main():
    t0 = time.time(); here = Path(__file__).resolve().parent
    assert here == DST / 'build', here
    man = dict(schema='nav3r-und-actual-clusters-ext360-build/v1', created=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), source_package=str(SRC), package=str(DST),
               builder=str(Path(__file__).resolve()), builder_sha256=sha(__file__), run_pipeline_main_file_sha256=sha(here / 'run_pipeline_main_ext360.txt'), copies={}, patches={})
    for name in COPY:
        s, d = SRC / name, DST / name
        assert s.is_file() and not d.exists(), name
        assert sha(s) == EXPECT_SRC_SHA[name], ('source differs from the frozen original', name)
        shutil.copyfile(s, d)
        assert sha(d) == sha(s), ('copy not byte-identical', name)
        man['copies'][name] = dict(source_sha256=sha(s), copy_sha256=sha(d), byte_identical=True)
    for name, plist in patches(here).items():
        p = DST / name; text = p.read_text(); rec = []
        for label, old, new in plist:
            if old is None:  # run_pipeline main(): from 'def main():' to the __main__ guard
                i = text.index('def main():\n'); j = text.index("if __name__=='__main__':main()")
                old = text[i:j]
            n = text.count(old)
            assert n == 1, (name, label, 'anchor count', n)
            text = text.replace(old, new)
            rec.append(dict(label=label, old=old, new=new, count_before=1))
        compile(text, name, 'exec')
        bad = [x for x in FORBIDDEN[name] if x in text]
        assert not bad, (name, 'forbidden literal left', bad)
        p.write_text(text)
        man['patches'][name] = dict(source_sha256=man['copies'][name]['source_sha256'], patched_sha256=sha(p), patches=rec, forbidden_absent=FORBIDDEN[name])
        man['copies'][name].update(byte_identical=False, copy_sha256_after_patch=sha(p))
    man['seconds'] = round(time.time() - t0, 2)
    out = here / 'build_manifest_clusters.json'; assert not out.exists()
    out.write_text(json.dumps(man, indent=1))
    print(json.dumps({n: dict(patches=len(v['patches']), sha=v['patched_sha256'][:12]) for n, v in man['patches'].items()}, indent=1))


if __name__ == '__main__':
    sys.dont_write_bytecode = True
    main()
