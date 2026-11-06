"""Which deployment fields differ, trial vs frozen, and the same comparison frozen-repro vs frozen-published (noise floor)."""
import json,os,sys
sys.path.insert(0,os.path.dirname(__file__))
from cmp_und import walk,num_diff,rows
HH=os.environ['HOME']; O=HH+'/_orig/runtime/publication'; W=os.environ['W']; PK=W+'/runtime/publication/bare_understanding_actual_clusters_ext360_20261011_r1'
pub={(r['identity'],r['decision']):r for r in rows(O+'/bare_understanding_actual_clusters_ext360_20261011_r1/replay_full_r1/merged/deployment.jsonl')}
rep={(r['identity'],r['decision']):r for r in rows(O+'/bare_und_fixed_abl_ext360_20261019_r1/arms/nav3r_repro_r1/replay/merged/deployment.jsonl')}
tr={(r['identity'],r['decision']):r for r in rows(PK+'/trialund_replay2_r1/merged/deployment.jsonl')}
skip=('cluster_path','arm','arm_info','p1_points')
def diffs(a,b):
    out=[]
    for p,x,y in walk({k:v for k,v in a.items() if k not in skip},{k:v for k,v in b.items() if k not in skip}):
        out.append((p,x,y))
    return out
print('--- trial vs frozen published, largest diffs per decision')
for k in sorted(tr):
    d=diffs(tr[k],pub[k]); nd=[(num_diff(x,y) or 0,p,x,y) for p,x,y in d]; nd.sort(key=lambda t:-t[0])
    print(k[0][:12],k[1],len(d),[(p,x,y) for _,p,x,y in nd[:3]])
print('--- noise floor: frozen nav3r_repro_r1 vs frozen published, all 2931 rows')
import collections
c=collections.Counter(); mx=collections.defaultdict(float); ntot=0; rowsame=0; bigint=[]
for k in pub:
    d=diffs(rep[k],pub[k]); ntot+=1; rowsame+=not d
    for p,x,y in d:
        top='.'.join(p.split('.')[1:3]).split('[')[0]; c[top]+=1
        nd=num_diff(x,y)
        if nd is not None: mx[top]=max(mx[top],nd)
print('rows',ntot,'rows fully identical',rowsame)
print('key shas equal: map',sum(rep[k]['map_sha']==pub[k]['map_sha'] for k in pub),'package',sum(rep[k]['package_sha']==pub[k]['package_sha'] for k in pub),'point_selected',sum(rep[k]['point_selected']==pub[k]['point_selected'] for k in pub),'winner_n',sum((rep[k]['winner'] or {}).get('n')==(pub[k]['winner'] or {}).get('n') for k in pub),'reason',sum(rep[k]['audit'].get('reason')==pub[k]['audit'].get('reason') for k in pub))
for t,v in c.most_common(14): print('  ',t,v,'max',mx.get(t))
print('--- same rows in the frozen repro vs frozen published')
for k in sorted(tr):
    d=diffs(rep[k],pub[k]); nd=[(num_diff(x,y) or 0,p,x,y) for p,x,y in d]; nd.sort(key=lambda t:-t[0])
    print(k[0][:12],k[1],len(d),[(p,x,y) for _,p,x,y in nd[:2]])
