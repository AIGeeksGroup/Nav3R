#!/usr/bin/env python3
# read-only scan of the closure roots' text files for hidden deps
import os,re,sys,json,collections
H="/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju"
R=H+"/workspace/physbench_nav3r_objectnav_20260814/runtime"
A=R+"/publication/release_prep_20261105_r1/wipe_audit/agent"
roots_json=json.load(open(R+"/publication/release_prep_20261105_r1/closure_roots_v4.json"))
roots=[]
for g,v in roots_json["groups"].items():
    for r in v["roots"]:
        roots.append(r)
extra=["runtime/publication/bare_redo_head_20261007_r1","runtime/publication/bare_r2_pointwise_semantics_20260920_r1","runtime/publication/bare_s1_pointsem_finetune_20260921_r1","runtime/publication/bare_memhorizon_20261001_r1","runtime/publication/bare_understanding_iou_e1p1_20261009_r1","runtime/publication/bare_train_semantic_labels_20260920_r1"]
BASE=H+"/workspace/physbench_nav3r_objectnav_20260814"
SKIPD={"runs","__pycache__","smoke_runs","gt_clouds","replay_full_r1","scores_actual_r1","scores_actual_r2","rescore_dev","frames_r1","ref_scores","ref_scores_r1","rollout","replay","gt_clouds_v2_1","prepared_train_v2","prepared_train_v2_ident_index"}
EXT={".py",".sh",".json",".yaml",".yml",".md",".txt",".cfg",".toml",".env",""}
pat={
 'envset':re.compile(r'\b(HF_HOME|HF_HUB_[A-Z_]+|HUGGINGFACE_HUB_CACHE|TRANSFORMERS_[A-Z_]+|TORCH_HOME|TORCH_EXTENSIONS_DIR|XDG_CACHE_HOME|PYTHONPATH|LD_LIBRARY_PATH|LD_PRELOAD|CUDA_HOME|CUDA_PATH|MAGNUM_[A-Z_]+|__EGL_VENDOR_LIBRARY_[A-Z]+|EGL_[A-Z_]+|HABITAT_[A-Z_]+|NLTK_DATA|TRITON_[A-Z_]+|PYTHONPYCACHEPREFIX|TMPDIR|CONDA_[A-Z_]+|OMP_NUM_THREADS|MPLCONFIGDIR|GLOG_[a-z]+|PIP_[A-Z_]+)\b'),
 'abspath':re.compile(r'(/mnt/einsia[^\s"\'`,;:)\]}]*|/home/[^\s"\'`,;:)\]}]+|/root/[^\s"\'`,;:)\]}]+|/tmp/[^\s"\'`,;:)\]}]+|/dev/shm[^\s"\'`,;:)\]}]*|~/[^\s"\'`,;:)\]}]+|/opt/[^\s"\'`,;:)\]}]+|/usr/local/[^\s"\'`,;:)\]}]+)'),
}
cnt=collections.Counter(); ex={}
abspre=collections.Counter(); absex={}
nfiles=0
for r in roots+extra+["runtime/staging/memory_fix_20260921/code"]:
    top=os.path.join(BASE,r)
    for dp,dn,fn in os.walk(top):
        dn[:]=[d for d in dn if d not in SKIPD and not d.startswith("smoke")]
        for f in fn:
            if os.path.splitext(f)[1] not in EXT: continue
            p=os.path.join(dp,f)
            try:
                if os.path.islink(p) or os.path.getsize(p)>3_000_000: continue
                s=open(p,errors="replace").read()
            except Exception: continue
            nfiles+=1
            for m in pat['envset'].finditer(s):
                k=m.group(1); cnt[k]+=1
                ex.setdefault(k,p.replace(BASE+"/",""))
            for m in pat['abspath'].finditer(s):
                v=m.group(1).replace(H,"~")
                if v.startswith("~/workspace/physbench_nav3r_objectnav_20260814/runtime/"):
                    v2="RUNTIME/"+"/".join(v.split("/")[4:5])
                    if v2 in("RUNTIME/publication",): 
                        continue
                else:
                    v2="/".join(v.split("/")[:5])
                abspre[v2]+=1
                absex.setdefault(v2,(p.replace(BASE+"/",""),v))
print("files scanned",nfiles)
print("ENV");
for k,v in cnt.most_common(): print(v,k,ex[k])
print("ABS prefixes")
for k,v in abspre.most_common(150): print(v,k,absex[k][0][-90:],"::",absex[k][1][:110])
