"""Untuned, GT-free candidate-guided instance geometry rules, isolated v1."""
import numpy as np
from scipy import ndimage

RULES=dict(voxel_m=.10,minpts=30,max_seeds=16,seed_support_padding_m=.15,
           seed_duplicate_iou=.5,min_point_retention=.95,min_box_edge_m=.2)

def box_iou(a,b):
    a=np.asarray(a);b=np.asarray(b);iv=np.maximum(np.minimum(a[:3]+a[3:]/2,b[:3]+b[3:]/2)-np.maximum(a[:3]-a[3:]/2,b[:3]-b[3:]/2),0).prod()
    den=a[3:].prod()+b[3:].prod()-iv
    return float(iv/den) if den>0 else 0.

def robust_bounds(pts,minpts=30,retention=.95):
    pts=np.asarray(pts);assert pts.ndim==2 and pts.shape[1]==3 and np.isfinite(pts).all()
    lo=pts.min(0);hi=pts.max(0);k=minpts-1 if len(pts)>=4*minpts else 0
    order=np.sort(pts,axis=0)
    while k:
        l=order[k];h=order[-k-1];keep=np.all((pts>=l)&(pts<=h),axis=1)
        if keep.mean()>=retention and keep.sum()>=minpts:lo=l;hi=h;break
        k//=2
    keep=np.all((pts>=lo)&(pts<=hi),axis=1)
    assert keep.mean()>=retention
    return dict(center=(lo+hi)/2,size=np.maximum(hi-lo,.2),keep=keep,trim_k=int(k),retained_fraction=float(keep.mean()))

def connected(indices,world,voxel=.10,minpts=30):
    if len(indices)<minpts:return []
    v=np.floor(world[indices]/voxel).astype(np.int64);v-=v.min(0);shape=tuple(int(x)+1 for x in v.max(0))
    if np.prod(shape,dtype=float)>60_000_000:raise ValueError('grid too large')
    grid=np.zeros(shape,bool);grid[tuple(v.T)]=True
    lab,n=ndimage.label(grid,structure=ndimage.generate_binary_structure(3,1));ids=lab[tuple(v.T)]
    return [indices[ids==i] for i in range(1,n+1) if (ids==i).sum()>=minpts]

def split_parent(indices,world,native_boxes,native_logits,rules=RULES):
    """Seeds are measured native proposals, never GT; assignment has no labels."""
    pts=world[indices];seeds=[]
    for k in sorted(range(len(native_boxes)),key=lambda k:(-float(native_logits[k]),k)):
        b=native_boxes[k]
        support=np.all(np.abs(pts-b[:3])<=b[3:]/2+rules['seed_support_padding_m'],axis=1)
        if support.sum()<rules['minpts']:continue
        if any(box_iou(b,native_boxes[s])>=rules['seed_duplicate_iou'] for s in seeds):continue
        seeds.append(k)
        if len(seeds)==rules['max_seeds']:break
    partitions=[indices]
    if len(seeds)>=2:
        # Native centre supplies an instance anchor; Euclidean Voronoi assignment
        # avoids favoring large boxes through size-normalized distances.
        centres=native_boxes[seeds,:3]
        nearest=np.argmin(np.sum((pts[:,None,:]-centres[None,:,:])**2,axis=2),axis=1)
        partitions=[indices[nearest==k] for k in range(len(seeds))]
    out=[]
    for k,partition in enumerate(partitions):
        for child in connected(partition,world,rules['voxel_m'],rules['minpts']):
            bounds=robust_bounds(world[child],rules['minpts'],rules['min_point_retention'])
            retained=child[bounds['keep']]
            assert len(retained)>=rules['minpts']
            out.append(dict(indices=retained,untrimmed_n=len(child),seed_native_index=seeds[k] if len(seeds)>=2 else None,
                            center=bounds['center'],size=bounds['size'],retained_fraction=bounds['retained_fraction'],trim_k=bounds['trim_k']))
    return out

def tests():
    rng=np.random.default_rng(42)
    a=rng.uniform([.01,.01,.01],[.31,.31,.31],(500,3));b=a+[.6,0,0]
    bridge=np.array([[x,.15,.15] for x in np.arange(.3,.61,.07)])
    pts=np.vstack([a,b,bridge]);nb=np.array([[.16,.16,.16,.3,.3,.3],[.76,.16,.16,.3,.3,.3]])
    children=split_parent(np.arange(len(pts)),pts,nb,np.array([2.,1.]))
    assert len(children)==2 and all(len(c['indices'])>=30 for c in children)
    assert not set(children[0]['indices'])&set(children[1]['indices'])
    dupe=split_parent(np.arange(len(pts)),pts,np.vstack([nb,nb[0]]),np.array([2.,1.,0.]))
    assert len(dupe)==2
    small=rng.uniform(0,1,(385,3));small=np.vstack([small,[[9,0,0]]]);bounds=robust_bounds(small)
    assert bounds['retained_fraction']>=.95
    assert robust_bounds(np.zeros((30,3)))['trim_k']==0
    moved=split_parent(np.arange(len(pts)),pts+[2,3,4],nb+np.array([2,3,4,0,0,0]),np.array([2.,1.]))
    assert len(moved)==len(children)
    for x,y in zip(children,moved):assert np.array_equal(x['indices'],y['indices']) and np.allclose(x['center']+[2,3,4],y['center'])
    again=split_parent(np.arange(len(pts)),pts,nb,np.array([2.,1.]))
    assert all(np.array_equal(x['indices'],y['indices']) for x,y in zip(children,again))
    assert split_parent(np.arange(20),pts,nb,np.array([2.,1.]))==[]
    assert box_iou(nb[0],nb[0])==1 and box_iou(nb[0],nb[1])==0
    return dict(seed_split=True,no_duplicate_members=True,duplicate_seed_nms=True,small_cluster_retention=True,small_untouched=True,
                translation=True,deterministic=True,minpts=True,iou=True)

if __name__=='__main__':print(tests())
