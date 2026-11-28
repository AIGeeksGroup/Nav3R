"""GT-free candidate geometry prototype, NOT an enabled production policy.

Split diagonal-only voxel connections, then protect box bounds against tails
supported by fewer than the existing minpts points. No GT or category priors.
Every child needs verifier re-scoring, persistence and train-only calibration;
never copy the parent's q to its children. Original deployed files unchanged.
"""
import numpy as np
from scipy import ndimage

def repair_candidates(points, voxel_m, minpts):
    points=np.asarray(points)
    if points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all():
        raise ValueError('finite Nx3 points required')
    if voxel_m<=0 or minpts<2:raise ValueError('positive voxel and minpts>=2 required')
    if len(points)<minpts:return []
    v=np.floor(points/voxel_m).astype(np.int64);v-=v.min(0);shape=tuple(int(x)+1 for x in v.max(0))
    if np.prod(shape,dtype=np.float64)>60_000_000:raise ValueError('grid too large; no silent fallback')
    grid=np.zeros(shape,bool);grid[tuple(v.T)]=True
    labels,n=ndimage.label(grid,structure=ndimage.generate_binary_structure(3,1));ids=labels[tuple(v.T)]
    children=[]
    for i in range(1,n+1):
        idx=np.flatnonzero(ids==i)
        if len(idx)<minpts:continue
        pts=points[idx];lo=pts.min(0);hi=pts.max(0)
        # At most minpts-1 samples at either axis extreme can determine the
        # untrimmed bound. Keep small fragments untouched to avoid collapse.
        if len(pts)>=4*minpts:
            order=np.sort(pts,axis=0);robustlo=order[minpts-1];robusthi=order[-minpts]
        else:robustlo=lo.copy();robusthi=hi.copy()
        if np.any(robusthi<robustlo):raise AssertionError('reversed bounds')
        center=(robustlo+robusthi)/2;size=np.maximum(robusthi-robustlo,.2)
        keep=np.all((pts>=robustlo)&(pts<=robusthi),axis=1)
        children.append(dict(indices=idx,raw_center=(lo+hi)/2,raw_size=np.maximum(hi-lo,.2),center=center,size=size,
                             retained_fraction=float(keep.mean()),requires_verifier_rescore=True))
    return sorted(children,key=lambda r:(-len(r['indices']),tuple(r['center'])))

def tests():
    # Two cubes touching only diagonally: old 26-connectivity merges them.
    a=np.array([[x,y,z] for x in [.01,.11] for y in [.01,.11] for z in [.01,.11]])
    b=a+.2;points=np.repeat(np.vstack([a,b]),10,axis=0)
    r=repair_candidates(points,.1,30);assert len(r)==2
    assert sorted(len(x['indices']) for x in r)==[80,80]
    assert all(x['requires_verifier_rescore'] for x in r)
    # Extreme tail is connected by a sparse axis chain; enough dense support
    # exists that bounds do not follow that tail. No GT used by the function.
    rng=np.random.default_rng(42);core=rng.uniform(.01,.19,(2000,3));tail=np.array([[x,.05,.05] for x in np.arange(.2,1.11,.09)])
    pts=np.vstack([core,tail]);r=repair_candidates(pts,.1,30);assert len(r)==1
    assert r[0]['raw_size'][0]>.9 and r[0]['size'][0]<.25
    r2=repair_candidates(pts,.1,30);assert np.array_equal(r[0]['center'],r2[0]['center'])
    shifted=repair_candidates(pts+np.array([2.,3.,4.]),.1,30)
    assert np.allclose(shifted[0]['center'],r[0]['center']+[2.,3.,4.])
    assert (r[0]['size']>=.2).all()
    assert repair_candidates(np.zeros((29,3)),.1,30)==[]
    try:repair_candidates(np.array([[np.nan,0,0]]),.1,30);raise AssertionError()
    except ValueError:pass
    return dict(diagonal_split=True,sparse_tail=True,deterministic=True,translation=True,minimum_extent=True,small_cluster=True,finite_guard=True)

if __name__=='__main__':print(tests())
