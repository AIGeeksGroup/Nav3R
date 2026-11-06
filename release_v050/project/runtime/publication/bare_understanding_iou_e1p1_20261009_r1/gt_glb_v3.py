"""Full HM3D semantic mesh boxes, glTF linear COLOR_0 -> annotation sRGB.

Only standard accessor/TRS and fixed dataset stage axes. No GT-fit alignment.
Spec: https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html
"""
import csv
import hashlib
import io
import json
import struct
import time
import traceback
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parent/'physbench_understanding_long_history_v2_20260915_r1/assets/evaluation_scene_root'
TYPES = {5121:'u1',5123:'<u2',5125:'<u4',5126:'<f4',5120:'i1',5122:'<i2'}
DIMS = {'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4}


def glb(path):
    data=path.read_bytes()
    magic,version,length=struct.unpack_from('<III',data)
    assert magic==0x46546c67 and version==2 and length==len(data)
    n,kind=struct.unpack_from('<II',data,12)
    assert kind==0x4e4f534a
    j=json.loads(data[20:20+n])
    size,kind=struct.unpack_from('<II',data,20+n)
    assert kind==0x004e4942
    binary=data[28+n:28+n+size]
    assert len(binary)==size and len(j['buffers'])==1 and 'uri' not in j['buffers'][0]
    return j,binary


def accessor(j,binary,index,normalize=True):
    a=j['accessors'][index]
    assert 'sparse' not in a, 'unsupported sparse accessor: fail rather than silently misread'
    v=j['bufferViews'][a['bufferView']]
    assert v.get('buffer',0)==0
    dtype=np.dtype(TYPES[a['componentType']]);d=DIMS[a['type']]
    offset=v.get('byteOffset',0)+a.get('byteOffset',0)
    stride=v.get('byteStride',d*dtype.itemsize)
    assert stride>=d*dtype.itemsize
    if a['count']:
        assert a.get('byteOffset',0)+(a['count']-1)*stride+d*dtype.itemsize<=v['byteLength']
    x=np.ndarray((a['count'],d),dtype=dtype,buffer=binary,offset=offset,strides=(stride,dtype.itemsize)).copy()
    if normalize and a.get('normalized',False):
        assert dtype.kind=='u', 'signed normalized colors unsupported'
        x=x.astype(np.float64)/np.iinfo(dtype).max
    return x


def srgb8(linear):
    linear=np.asarray(linear,dtype=np.float64)
    assert np.isfinite(linear).all() and (linear>=0).all() and (linear<=1).all()
    s=np.where(linear<=.0031308,12.92*linear,1.055*np.power(linear,1/2.4)-.055)
    return np.rint(np.clip(s,0,1)*255).astype(np.uint32)


def node_matrix(node):
    if 'matrix' in node:
        assert not any(k in node for k in ('translation','rotation','scale'))
        return np.asarray(node['matrix'],dtype=np.float64).reshape(4,4,order='F')
    x,y,z,w=node.get('rotation',[0,0,0,1])
    assert abs(x*x+y*y+z*z+w*w-1)<1e-5
    r=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
    m=np.eye(4);m[:3,:3]=r@np.diag(node.get('scale',[1,1,1]));m[:3,3]=node.get('translation',[0,0,0])
    return m


def transforms(j):
    root=j['scenes'][j.get('scene',0)]['nodes'];seen=set()
    def visit(i,parent):
        assert i not in seen, 'node reused or graph cycle'
        seen.add(i);n=j['nodes'][i];m=parent@node_matrix(n)
        if 'mesh' in n:
            assert 'skin' not in n
            yield n['mesh'],m
        for c in n.get('children',[]):yield from visit(c,m)
    for i in root:yield from visit(i,np.eye(4))


def extract(path,stage):
    assert stage['up']==[0,0,1] and stage['front']==[0,1,0] and stage['origin']==[0,0,0]
    j,b=glb(path)
    ann={};ambiguous={}
    for row in list(csv.reader(io.StringIO(path.with_suffix('.txt').read_text())))[1:]:
        if not row:continue
        color=int(row[1],16)
        entry=(int(row[0]),row[2])
        if color in ambiguous:
            ambiguous[color].append(entry)
        elif color in ann and ann[color]!=entry:
            ambiguous[color]=[ann.pop(color),entry]
        else:
            ann[color]=entry
    bounds={};unknown={};total=0;primitives=0
    axis=np.array([[1.,0,0],[0,0,1],[0,-1,0]])
    for mesh,m in transforms(j):
        for primitive in j['meshes'][mesh]['primitives']:
            assert primitive.get('mode',4)==4 and not primitive.get('extensions')
            attrs=primitive['attributes'];p=accessor(j,b,attrs['POSITION']).astype(np.float64)
            c=accessor(j,b,attrs['COLOR_0'])
            assert len(p)==len(c) and p.shape[1]==3
            # Never incorporate unreferenced vertices.
            if 'indices' in primitive:
                idx=np.unique(accessor(j,b,primitive['indices'],normalize=False).reshape(-1))
                assert idx.max()<len(p)
                p=p[idx];c=c[idx]
            p=(p@m[:3,:3].T+m[:3,3])@axis.T
            rgb=srgb8(c[:,:3]);packed=(rgb[:,0]<<16)|(rgb[:,1]<<8)|rgb[:,2]
            values,inverse=np.unique(packed,return_inverse=True)
            lo=np.full((len(values),3),np.inf);hi=np.full((len(values),3),-np.inf)
            np.minimum.at(lo,inverse,p);np.maximum.at(hi,inverse,p)
            for k,color in enumerate(values):
                color=int(color)
                if color in ambiguous:
                    continue  # Never arbitrarily assign geometry to a duplicate-ID color.
                if color not in ann:
                    if color!=0:unknown[color]=unknown.get(color,0)+int((inverse==k).sum())
                    continue
                sid,category=ann[color]
                if sid not in bounds:bounds[sid]=[lo[k],hi[k],category]
                else:bounds[sid][0]=np.minimum(bounds[sid][0],lo[k]);bounds[sid][1]=np.maximum(bounds[sid][1],hi[k])
            total+=len(p);primitives+=1
    objs={str(sid):dict(center=((v[0]+v[1])/2).tolist(),size=(v[1]-v[0]).tolist(),category=v[2]) for sid,v in bounds.items()}
    return dict(source='full_GLTF_semantic_vertices_linear_to_sRGB',mesh_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                semantic_txt_sha256=hashlib.sha256(path.with_suffix('.txt').read_bytes()).hexdigest(),objects=objs,
                primitives=primitives,vertices=total,unknown_nonbackground_colors={f'{k:06X}':v for k,v in unknown.items()},
                ambiguous_annotation_colors={f'{k:06X}':v for k,v in ambiguous.items()},
                fixed_stage_transform=axis.tolist())


def tests():
    rgb=np.array([[0,0,0],[255,255,255],[3,165,177],[38,132,195]],dtype=np.float64)/255
    linear=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
    assert np.array_equal(srgb8(linear),np.rint(rgb*255).astype(np.uint32))
    assert np.array_equal(srgb8(np.rint(linear*65535)/65535),np.rint(rgb*255).astype(np.uint32))
    assert np.allclose(node_matrix({'translation':[1,2,3],'scale':[2,3,4]})@np.array([1,1,1,1]),[3,5,7,1])
    assert np.array_equal(node_matrix({'matrix':np.arange(16).reshape(4,4).ravel(order='F').tolist()}),np.arange(16).reshape(4,4))
    fake={'accessors':[{'bufferView':0,'count':2,'componentType':5123,'type':'VEC3','normalized':True}],
          'bufferViews':[{'byteOffset':2,'byteLength':16,'byteStride':8}]}
    binary=b'xx'+struct.pack('<HHHHHHHH',0,65535,32768,99,65535,0,16384,99)
    a=accessor(fake,binary,0);assert np.allclose(a,[[0,1,32768/65535],[1,0,16384/65535]])
    return 5


def main():
    out=HERE/'gt_boxes_glb_v3';out.mkdir(exist_ok=True)
    panel=json.loads((HERE/'panel.json').read_text())
    cfg=json.load(open(ASSETS/'hm3d_annotated_val_basis.scene_dataset_config.json'))
    assert set(cfg['stages'])=={'paths','default_attributes'}, 'per-scene overrides need explicit handling'
    status=dict(stage='extracting_verified_glb',started=time.time(),completed=0,scenes=36,unit_tests_passed=tests(),missing_targets=[],unknown_colors=[],ambiguous_annotations=[],coordinate_checks=[])
    def save():(HERE/'gt_glb_status_v3.json').write_text(json.dumps(status,indent=2))
    save()
    try:
        for scene in sorted({r['scene'] for r in panel}):
            matches=list(ASSETS.glob('*/'+scene+'.semantic.glb'));assert len(matches)==1
            data=extract(matches[0],cfg['stages']['default_attributes']);data['scene']=scene
            rows=[r for r in panel if r['scene']==scene]
            required={i for r in rows for i in r['target_ids']}
            valid={int(i) for i,o in data['objects'].items() if all(s>0 for s in o['size'])}
            missing=sorted(required-valid);data['missing_targets']=missing
            if missing:status['missing_targets'].append(dict(scene=scene,ids=missing))
            if data['unknown_nonbackground_colors']:status['unknown_colors'].append(dict(scene=scene,colors=data['unknown_nonbackground_colors']))
            if data['ambiguous_annotation_colors']:status['ambiguous_annotations'].append(dict(scene=scene,colors=data['ambiguous_annotation_colors']))
            inside=points=0;max_outside=0.
            # Check the fixed transform against independent observed target geometry.
            # Coordinates are checked, NEVER fitted to these observations.
            for r in rows:
                with np.load(r['gt_path']) as g:
                    xyz=g['xyz_rel_fp16'].astype(np.float64)+g['origin'];ids=g['instance']
                    for sid in r['visible_target_ids']:
                        if sid not in valid:continue
                        p=xyz[ids==sid];o=data['objects'][str(sid)];ctr=np.array(o['center']);half=np.array(o['size'])/2
                        excess=np.maximum(np.abs(p-ctr)-half,0).max(axis=1)
                        points+=len(p);inside+=int((excess<=.1).sum())
                        if len(excess):max_outside=max(max_outside,float(excess.max()))
            check=dict(scene=scene,target_points=points,inside_bbox_plus_0_1m=inside,inside_fraction=inside/points if points else None,max_outside_m=max_outside)
            status['coordinate_checks'].append(check);data['coordinate_check']=check
            (out/f'{scene}.json').write_text(json.dumps(data,indent=1))
            status['completed']+=1;save();print(json.dumps(dict(missing=missing,unknown_colors=len(data['unknown_nonbackground_colors']),**check)),flush=True)
        bad=[x for x in status['coordinate_checks'] if x['target_points'] and x['inside_fraction']<.99]
        status['coordinate_gate_failures']=bad
        # Keep unlabeled/background color evidence. Completeness gate is ALL
        # official target IDs and independently observed target coordinates.
        # Ambiguous colors are never assigned; any target involved still fails.
        status['stage']='gt_glb_complete_ready_evaluator' if not(status['missing_targets'] or bad) else 'blocked_glb_validation'
    except Exception:status.update(stage='blocked_glb_implementation',error=traceback.format_exc())
    status['finished']=time.time();save()
    if status['stage'].startswith('blocked'):raise SystemExit(1)


if __name__=='__main__':main()
