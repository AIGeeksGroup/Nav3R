import os,collections
A="/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication/release_prep_20261105_r1/wipe_audit/agent"
H="/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju"
R=H+"/workspace/physbench_nav3r_objectnav_20260814/runtime"
rows=[l.rstrip("\n").split("\t") for l in open(A+"/symlinks_project.tsv", errors="replace")]
b=collections.Counter(); ex={}
tg=collections.Counter(); tex={}
for r in rows:
    if len(r)<2: continue
    p,t=r[0],r[1]
    rel=p[len(R)+1:] if p.startswith(R) else p
    top="/".join(rel.split("/")[:2])
    real=os.path.realpath(p)
    rr=real[len(R)+1:] if real.startswith(R) else real
    tkey="/".join(rr.split("/")[:3])
    if not os.path.exists(p):
        b[top]+=1; ex.setdefault(top,(rel,t.replace(H,"~")))
    else:
        tg[(top,tkey)]+=1; tex.setdefault((top,tkey),(rel,t.replace(H,"~")))
print("BROKEN by pkg")
for k,v in b.most_common(): print(v,k,ex[k])
print("\nLIVE by (pkg -> target root), top 80")
for k,v in tg.most_common(80): print(v,k[0],"->",k[1], tex[k][0][-70:], )
