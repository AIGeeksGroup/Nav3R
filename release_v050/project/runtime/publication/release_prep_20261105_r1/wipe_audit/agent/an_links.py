import os,sys,collections
A="/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication/release_prep_20261105_r1/wipe_audit/agent"
H="/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju"
W=H+"/workspace/physbench_nav3r_objectnav_20260814"
for name in ["symlinks_project.tsv","symlinks_envs.tsv"]:
    rows=[l.rstrip("\n").split("\t") for l in open(A+"/"+name, errors="replace")]
    c=collections.Counter(); ex={}; broken=collections.Counter(); bex={}
    out=open(A+"/"+name+".external","w")
    for r in rows:
        if len(r)<2: continue
        p,t=r[0],r[1]
        real=os.path.realpath(p)
        exists=os.path.exists(p)
        inside=real.startswith(W+"/")
        key="/".join(real.split("/")[:12]) if inside else "/".join(real.split("/")[:9])
        if not exists:
            k2="/".join(p.split("/")[8:11])
            broken[k2]+=1; bex.setdefault(k2,(p,t))
        if not inside:
            c[key]+=1; ex.setdefault(key,(p,t))
            out.write(f"{p}\t{t}\t{real}\t{exists}\n")
    print("==",name,len(rows),"outside-project:",sum(c.values()),"broken:",sum(broken.values()))
    for k,v in c.most_common(60): print(v,k,"  e.g.",ex[k][0].replace(H,"~"),"->",ex[k][1].replace(H,"~"))
    print("-- broken")
    for k,v in broken.most_common(40): print(v,k,"  e.g.",bex[k][0].replace(H,"~"),"->",bex[k][1].replace(H,"~"))
