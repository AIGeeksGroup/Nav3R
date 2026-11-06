#!/usr/bin/env python3
import os,sys,json,glob,re,collections
H="/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju"
R=H+"/workspace/physbench_nav3r_objectnav_20260814/runtime"
ENVS=[R+"/physbench_envs/envs/physbench-objectnav-mtu3d",R+"/physbench_envs/envs/physbench-objectnav-habitat39",R+"/physbench_envs/envs/physbench-nav3r-reconstruction",R+"/physbench_envs/envs/hsim023_verify",H+"/miniconda3/envs/physbench-objectnav-main",H+"/miniconda3/envs/physbench-objectnav-ptv3"]
INT=re.compile(r'(minkowski|spconv|flash|pointops|pointnet|pointgroup|torch[-_]scatter|torch[-_]sparse|torch[-_]cluster|torch[-_]geometric|xformers|habitat|magnum|fastsam|ultralytics|gsplat|diff[-_]gauss|sonata|ptv3|open3d|nerfstudio|clip|transformers|torch$|torchvision|numpy$|scipy|timm|safetensors|hydra|lightning|accelerate|triton|cumm|pccm|pycolmap|numba|trimesh|nltk|sentence)',re.I)
for e in ENVS:
    print("=======",e.replace(H,"~"))
    if not os.path.isdir(e): print("MISSING"); continue
    sps=glob.glob(e+"/lib/python3*/site-packages")
    for sp in sps:
        print("site:",sp.replace(H,"~"))
        py=os.path.basename(os.path.dirname(sp))
        nonpip=[];direct=[];keep=[]
        n=0
        for d in sorted(glob.glob(sp+"/*.dist-info")+glob.glob(sp+"/*.egg-info")+glob.glob(sp+"/*.egg")):
            n+=1
            b=os.path.basename(d)
            inst=""
            ip=d+"/INSTALLER"
            if os.path.isfile(ip): inst=open(ip).read().strip()
            du=d+"/direct_url.json"
            if os.path.isfile(du):
                try:
                    j=json.load(open(du)); direct.append((b,j.get("url"),j.get("vcs_info") or j.get("dir_info") or ""))
                except Exception as x: direct.append((b,"?",str(x)))
            if not b.endswith(".dist-info") or inst not in("pip","uv",""):
                nonpip.append((b,inst))
            if INT.search(b): keep.append((b,inst))
        print("packages:",n)
        print("KEY:",", ".join(f"{a}[{i}]" for a,i in keep))
        print("DIRECT_URL:"); [print("  ",x) for x in direct]
        print("NONPIP(egg/conda not pip):",len(nonpip)); 
        cc=[x for x in nonpip if x[1]!="conda"]
        [print("  ",x) for x in cc[:40]]
        print("PTH/EGG-LINK:")
        for f in glob.glob(sp+"/*.pth")+glob.glob(sp+"/*.egg-link")+glob.glob(sp+"/__editable__*"):
            try: c=open(f,errors="replace").read()[:300].replace("\n"," | ")
            except: c=""
            print("  ",os.path.basename(f),"=>",c.replace(H,"~"))
        # non-empty ext modules grouped by top package
        ext=collections.Counter()
        for dp,dn,fn in os.walk(sp):
            for x in fn:
                if x.endswith(".so"):
                    rel=os.path.relpath(dp,sp).split("/")[0]
                    ext[rel]+=1
        print("SO top:",", ".join(f"{k}:{v}" for k,v in ext.most_common(60)))
    print("conda-meta pkgs:",len(glob.glob(e+"/conda-meta/*.json")))
    hist=e+"/conda-meta/history"
    if os.path.isfile(hist):
        s=open(hist,errors="replace").read()
        cmds=[l for l in s.splitlines() if l.startswith("# cmd") or l.startswith("# update specs") or l.startswith("# install specs")]
        print("history cmds:",len(cmds)); print("\n".join(c[:220].replace(H,"~") for c in cmds[:14]))
    for m in glob.glob(e+"/.physbench*"): print("marker",os.path.basename(m))
