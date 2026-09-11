"""CPU-only reconstruction of v030 reported tables from immutable measurements.

No simulator, checkpoint loading, navigation rerun, or source writes. All raw
record paths are manifest-pinned, rebased to --asset-root and SHA256 checked.
"""
import argparse
from collections import defaultdict
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import numpy as np

RELEASE=Path(__file__).resolve().parents[1]
OLD='/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/'
DIAG=RELEASE/'components/diagnostics'
CPL=RELEASE/'components/cpl_remote'
sys.path.insert(0,str(CPL/'scripts'))
sys.path.insert(0,str(DIAG/'code'))
import analyze_stop_latency_e0 as e0
import analyze_cpl66_stop025 as mechanism
import analyze_cpl983_paired_r22 as full_original

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()

def compare_nested(actual,expected,where=''):
    if isinstance(expected,dict):
        for k,v in expected.items():compare_nested(actual[k],v,where+'/'+k)
    elif isinstance(expected,list):
        if len(actual)!=len(expected):raise ValueError('Length mismatch '+where)
        for i,(a,e) in enumerate(zip(actual,expected)):compare_nested(a,e,where+'/'+str(i))
    elif isinstance(expected,(float,int)) and not isinstance(expected,bool):
        if not math.isclose(actual,expected,rel_tol=1e-9,abs_tol=1e-9):raise ValueError(f'{where}: {actual} != {expected}')
    elif actual!=expected:raise ValueError(f'{where}: {actual!r} != {expected!r}')

class Sources:
    def __init__(self,root):self.root=root;self.checked=[]
    def path(self,old):
        if not str(old).startswith(OLD):raise ValueError('Unrecognized source root '+str(old))
        return self.root/str(old)[len(OLD):]
    def rows(self,files,expected_n,selection=None):
        out={}
        for item in files:
            path=self.path(item['path'])
            actual=sha(path)
            if actual!=item['sha256']:raise ValueError('SHA mismatch '+str(path))
            self.checked.append({'path':str(path.relative_to(self.root)),'sha256':actual})
            with path.open(encoding='utf-8') as f:
                for line in f:
                    if not line.strip():continue
                    row=json.loads(line);i=row['identity_sha256']
                    if row['status']!='complete' or i in out:raise ValueError('Incomplete/duplicate identity '+i)
                    if type(row.get('stop_called')) is not bool:raise ValueError('Missing/nonboolean STOP '+i)
                    for k in ('initial_dtg_m','final_dtg_m','path_length_m'):
                        if not math.isfinite(float(row[k])) or row[k]<0:raise ValueError('Invalid distance '+i)
                    e0.derive_row(row)  # includes canonical STOP/action consistency check
                    out[i]=row
        if len(out)!=expected_n:raise ValueError(f'Expected {expected_n}, got {len(out)}')
        if selection is not None:
            expected={x['identity_sha256']:x for x in selection['episodes']}
            if set(out)!=set(expected):raise ValueError('Selection identity mismatch')
            for i,r in out.items():
                for k in ('scene_id','episode_id'):
                    if str(r[k])!=str(expected[i][k]):raise ValueError('Selection '+k+' mismatch')
        return out

def reconstruction():
    root=RELEASE/'evidence/reconstruction'
    hm={arm:read(root/'recon_phase3_20260721/final_test'/folder/'HM3D/metrics.json')
        for arm,folder in [('binary','phase1_fixed_binary_input_both'),('confidence','candidate')]}
    keys=['raw_acc','raw_comp','metric_acc','metric_comp'];result={}
    for arm,d in hm.items():
        if len(d['scenes'])!=6:raise ValueError('Not six HM3D scenes')
        result[arm]={k:float(np.mean([s[k] for s in d['scenes']])) for k in keys}
        compare_nested(result[arm],{k:d['mean'][k] for k in keys},'tableII/'+arm)
    external={}
    for arm,folder in [('binary','same_policy_phase1'),('confidence','phase3am')]:
        data=[read(root/'external_blind_phase3aq'/folder/d/'metrics.json') for d in ('7scenes','NRGBD')]
        if [len(x['per_scene']) for x in data]!=[18,9]:raise ValueError('External18+9 mismatch')
        external[arm]={k:float(np.mean([s[k] for d in data for s in d['per_scene']])) for k in keys[:2]}
    facts=read(RELEASE/'paper/v030/results.facts.json')
    for arm,key in [('binary','binary_five_channel'),('confidence','confidence_six_channel')]:
        compare_nested(list(result[arm].values()),list(facts['reconstruction_formal_hm3d'][key].values()),'tableII')
    return {'hm3d6':result,'external27':external,'level':'Recompute aggregate from per-sequence measurements, not network inference'}

def primary320(src):
    ref=read(DIAG/'results/e0_stop_latency/e0_stop_latency_analysis.json')
    sel=read(DIAG/'configs/v191_fresh320_selection.json')
    raw={a:src.rows(v,320,sel) for a,v in ref['input_provenance']['raw_record_files'].items()}
    derived={a:{i:e0.derive_row(r) for i,r in rows.items()} for a,rows in raw.items()}
    summaries={a:e0.summarize(rows) for a,rows in derived.items()}
    compare_nested(summaries,ref['summaries'],'tableIII/summaries')
    comparisons={a:e0.compare(derived['correct'],derived[a],seed=seed,samples=100000) for a,seed in [('baseline',2026083101),('raw_rgbd',2026083111)]}
    latency={a:e0.latency_summary(r) for a,r in raw.items()}
    # Original comparison key spelling is retained in the archived reference.
    for a,v in comparisons.items():compare_nested(v,ref['comparisons']['correct_vs_'+a],'tableIII/'+a)
    return {'summaries':summaries,'comparisons':comparisons,'latency':latency,'raw_source_count':sum(len(r) for r in raw.values())}

def full983(src):
    folder=src.root/'runtime/objectnav_hm3d_v2/v191_cpl_full983_final_r21_20260908'
    manifest=read(folder/'source_manifest.json')
    selection=read(CPL/'selections/full_val36_all_valid.json')
    rows={a:src.rows([v for v in manifest['files'] if '/'+a+'/' in v['path']],983,selection) for a in ('baseline','correct')}
    archived=read(folder/'statistics_r22b/statistics.json')['scopes']['full983']['paired']
    paired,_=full_original.paired(rows['correct'],rows['baseline'],2026082421)
    compare_nested(paired,archived,'tableIV/r22b')
    summaries={a:e0.summarize({i:e0.derive_row(r) for i,r in rs.items()}) for a,rs in rows.items()}
    ref=read(folder/'statistics_stop025/statistics.json')
    for a in rows:
        compare_nested(summaries[a]['stop_sr_025_mtu3d_leq'],ref['summaries'][a]['sr_stop025'],'tableIV/STOPSR')
        compare_nested(summaries[a]['stop_spl_025_mtu3d_leq'],ref['summaries'][a]['spl_stop025'],'tableIV/STOPSPL')
    # Same fixed scene bootstrap as original STOP supplement (both columns together).
    scenes=sorted({str(r['scene_id']) for r in rows['baseline'].values()});values=[]
    for s in scenes:
        group=[]
        for i in sorted(rows['baseline']):
            if str(rows['baseline'][i]['scene_id'])!=s:continue
            b=e0.derive_row(rows['baseline'][i]);c=e0.derive_row(rows['correct'][i])
            group.append([c[k]-b[k] for k in ('stop_sr_025_mtu3d_leq','stop_spl_025_mtu3d_leq')])
        values.append(np.array(group))
    sums=np.array([v.sum(0) for v in values]);counts=np.array([len(v) for v in values]);rng=np.random.default_rng(2026082421);boot=[]
    for _ in range(100):
        choice=rng.integers(0,len(scenes),(1000,len(scenes)));boot.append(sums[choice].sum(1)/counts[choice].sum(1)[:,None])
    ci=np.quantile(np.concatenate(boot),[.025,.975],axis=0).T.tolist()
    compare_nested(ci,[ref['comparison']['sr_episode_weighted_scene_cluster_ci95'],
                       ref['comparison']['spl_episode_weighted_scene_cluster_ci95']],'tableIV/STOP-CI')
    return {'summaries':summaries,'paired_original_metrics':paired,'stop025_ci95':ci,'source_records':1966}

def figure4(src):
    ref=read(RELEASE/'components/cpl_local/results/mechanism66_stop025_20260908/analysis_stop025.json')
    sel=read(CPL/'selections/v187_cpl_val36_balanced66.json');order=sorted(x['identity_sha256'] for x in sel['episodes'])
    scenes=sorted({str(x['scene_id']) for x in sel['episodes']});expected={x['identity_sha256']:x for x in sel['episodes']}
    groups=[[i for i,k in enumerate(order) if str(expected[k]['scene_id'])==s] for s in scenes]
    matrices={};summaries={}
    for a in mechanism.LABELS:
        rs=src.rows([v for v in ref['sources'] if '/'+a+'/' in v['path']],66,sel)
        matrix=np.array([mechanism.measure(rs[i]) for i in order]);matrices[a]=matrix
        summaries[a]=dict(zip(mechanism.METRICS,matrix.mean(0).tolist()))
        compare_nested(summaries[a],{k:ref['summaries'][a][k] for k in mechanism.METRICS},'figure4/'+a)
    matrices['wrong_scene_mean']=np.mean([matrices['wrong_scene_'+str(i)] for i in (1,2,3)],0)
    summaries['wrong_scene_mean']=dict(zip(mechanism.METRICS,matrices['wrong_scene_mean'].mean(0).tolist()))
    choices=np.random.default_rng(2026090801).integers(0,36,size=(100000,36))
    comparisons={'correct_vs_'+a:mechanism.comparison(matrices['correct'],m,groups,choices) for a,m in matrices.items() if a!='correct'}
    compare_nested(comparisons,ref['comparisons'],'figure4/paired')
    return {'summaries':summaries,'comparisons':comparisons,'raw_records':660,'unique_identities':66,'scenes':36}

def diagnostics(src):
    result={}
    for name in ('e1_no_v183_formal_disjoint_pairs_r1','e2_every_observation_formal_disjoint_pairs_r2'):
        ref=read(DIAG/'results'/name/'analysis.json');prov=ref['provenance'];sel=read(src.path(prov['selection']['path']))
        rows={a:src.rows(prov[k],66,sel) for a,k in [('control','control_record_files'),('treatment','treatment_record_files')]}
        summaries={a:e0.summarize({i:e0.derive_row(r) for i,r in rs.items()}) for a,rs in rows.items()}
        reference=list(ref['summaries'].values())
        compare_nested(summaries['control'],reference[0],name+'/control')
        compare_nested(summaries['treatment'],reference[1],name+'/treatment')
        result[name]={'summaries':summaries,'raw_records':132,'mechanism_reference':ref['mechanism']}
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--asset-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError('Choose a new output directory')
    a.output.mkdir(parents=True);src=Sources(a.asset_root)
    result={}
    for name,fn in [('table_ii',lambda:reconstruction()),('table_iii',lambda:primary320(src)),('table_iv',lambda:full983(src)),('figure_4',lambda:figure4(src)),('diagnostics',lambda:diagnostics(src))]:
        print('RECOMPUTE',name,flush=True);value=fn();result[name]=value
        (a.output/(name+'.json')).write_text(json.dumps(value,indent=2)+'\n')
    receipt={'status':'passed','method':'raw record SHA + strict identities/STOP + frozen metric/bootstrap functions',
             'checked_raw_sources':src.checked,'network_inference_rerun':False,'paper_pdf_sha256':sha(RELEASE/'paper/v030/root.pdf')}
    (a.output/'verification.json').write_text(json.dumps(receipt,indent=2)+'\n');print('ALL PAPER NUMERICAL CHECKS PASSED',flush=True)

if __name__=='__main__':main()
