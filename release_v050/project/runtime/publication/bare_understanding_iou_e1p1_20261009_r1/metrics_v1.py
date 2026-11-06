"""Axis-aligned 3D IoU and deterministic all-points interpolated detection AP.

Inputs are scored boxes, not deployment +100 forced-winner logits.
This module does not choose samples, gates, score calibration or boxes.
"""
import math


def iou(a,b):
    if len(a)!=6 or len(b)!=6 or not all(math.isfinite(x) for x in list(a)+list(b)):
        raise ValueError('expected finite [cx,cy,cz,sx,sy,sz]')
    if any(x<=0 for x in list(a[3:])+list(b[3:])):raise ValueError('nonpositive size')
    inter=1.;va=1.;vb=1.
    for k in range(3):
        inter*=max(0.,min(a[k]+a[k+3]/2,b[k]+b[k+3]/2)-max(a[k]-a[k+3]/2,b[k]-b[k+3]/2))
        va*=a[k+3];vb*=b[k+3]
    return inter/(va+vb-inter)


def detection(predictions,truth,threshold):
    """truth maps frame keys to full visible target boxes.

    Each prediction: frame, box, score, unique stable_id. Best IoU GT is matched
    once; duplicates become FP. Frame keys separate repeated observations.
    """
    assert 0<threshold<=1
    for boxes in truth.values():
        for box in boxes:iou(box,box)
    stable=[p['stable_id'] for p in predictions]
    assert len(set(stable))==len(stable), 'duplicate prediction identity'
    for p in predictions:
        assert p['frame'] in truth, 'prediction outside frozen panel'
        assert math.isfinite(p['score']) and 0<=p['score']<=1
        iou(p['box'],p['box'])
    ranked=sorted(predictions,key=lambda p:(-p['score'],p['stable_id']))
    matched={frame:set() for frame in truth}
    tp=fp=0;counts=[]
    n=sum(len(boxes) for boxes in truth.values())
    for p in ranked:
        boxes=truth[p['frame']]
        overlaps=[iou(p['box'],b) for b in boxes]
        k=max(range(len(overlaps)),key=lambda j:overlaps[j]) if overlaps else None
        hit=k is not None and overlaps[k]>=threshold and k not in matched[p['frame']]
        if hit:tp+=1;matched[p['frame']].add(k)
        else:fp+=1
        counts.append((tp,fp))
    if not n:return dict(ap=None,recall=None,tp=tp,fp=fp,gt=0,predictions=len(ranked))
    recalls=[0.]+[t/n for t,f in counts]+[1.]
    precisions=[0.]+[t/(t+f) for t,f in counts]+[0.]
    for i in range(len(precisions)-2,-1,-1):precisions[i]=max(precisions[i],precisions[i+1])
    ap=sum((recalls[i+1]-recalls[i])*precisions[i+1] for i in range(len(recalls)-1) if recalls[i+1]!=recalls[i])
    return dict(ap=ap,recall=tp/n,tp=tp,fp=fp,gt=n,predictions=len(ranked))


def tests():
    a=[0,0,0,2,2,2];b=[10,0,0,2,2,2]
    assert iou(a,a)==1 and iou(a,b)==0
    assert iou(a,[0,0,0,1,1,1])==.125
    assert abs(iou(a,[1,0,0,2,2,2])-1/3)<1e-12
    def p(box,score,id,frame='f'):return dict(box=box,score=score,stable_id=id,frame=frame)
    assert detection([p(a,.8,'1')],{'f':[a]},.5)['ap']==1
    r=detection([p(b,.9,'0'),p(a,.8,'1')],{'f':[a]},.5);assert r['ap']==.5 and r['recall']==1
    r=detection([p(a,.9,'0'),p(a,.8,'1')],{'f':[a]},.5);assert r['tp']==1 and r['fp']==1 and r['ap']==1
    assert detection([],{'f':[a]},.5)['ap']==0
    assert detection([p(a,.8,'1')],{'f':[]},.5)['ap'] is None
    r=detection([p(a,.8,'1'),p(a,.8,'2','g')],{'f':[a],'g':[a]},.5);assert r['tp']==2
    assert detection([p([1,0,0,2,2,2],.8,'1')],{'f':[a]},1/3)['tp']==1
    try:detection([p(a,.9,'1'),p(a,.9,'1')],{'f':[a]},.5)
    except AssertionError:pass
    else:raise AssertionError('duplicate identity undetected')
    try:iou(a,[0,0,0,0,2,2])
    except ValueError:pass
    else:raise AssertionError('degenerate geometry undetected')
    return {'tests_passed':12}


if __name__=='__main__':print(tests())
