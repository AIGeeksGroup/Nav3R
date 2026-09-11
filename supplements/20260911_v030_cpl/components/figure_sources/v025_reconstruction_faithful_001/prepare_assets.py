"""Deterministic visualization of archived CC-STream3R outputs, never AI imagery.

Local PNGs are permitted by the author's explicit hybrid-figure approval.
No confidence map was archived; do not manufacture one.
"""
from pathlib import Path
import hashlib, json, shutil
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[3]
ASSET = REPO / 'paper/icra2027/versions/v016/figure_source/assets/ccstream3r_comparison'
OUT = ROOT / 'assets'
OUT.mkdir(parents=True, exist_ok=True)
source = ASSET / 'cc_stream3r_DoSbsoo4EAg_input_both.npy'
digest = hashlib.sha256(source.read_bytes()).hexdigest()
assert digest == 'e15fb7739d8b04c053166c0fbf0544e224a7626f4520a83bdd67c7ed34c61f2e'
d = np.load(source, allow_pickle=True).item()
rgb = np.clip(d['images_all'], 0, 1)
p = np.asarray(d['pts_all'], dtype=float)
mask = d['masks_all'] & np.isfinite(p).all(axis=-1)
poses = d['geometry_camera_poses_c2w']

def project(points, yaw, elev):
    # Data uses camera-like y-down coordinates; orthographic view stays fixed.
    a, e = np.deg2rad([yaw, elev])
    right = np.array([np.cos(a), 0, -np.sin(a)])
    forward = np.array([np.sin(a), 0, np.cos(a)])
    up = np.array([0, -1, 0]) * np.cos(e) + forward * np.sin(e)
    look = forward * np.cos(e) - np.array([0, -1, 0]) * np.sin(e)
    return np.stack([points @ right, -(points @ up)], axis=-1), points @ look

def cloud(frames, yaw, elev, size=(1000,650), bounds=None):
    ids = np.arange(5)[frames]
    pts = p[ids][mask[ids]]
    colors = (rgb[ids][mask[ids]] * 255).round().astype('uint8')
    xy, z = project(pts, yaw, elev)
    if bounds is None:
        xy_all, _ = project(p[mask], yaw, elev)
        lo, hi = xy_all.min(0), xy_all.max(0)
    else:
        lo, hi = bounds
    pad = 0.045 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    w, h = size
    scale = min((w-12)/(hi[0]-lo[0]), (h-12)/(hi[1]-lo[1]))
    center = (lo+hi)/2
    pixel = np.rint((xy-center)*scale + np.array(size)/2).astype(int)
    valid = ((pixel>=1)&(pixel<np.array(size)-2)).all(1)
    pixel, colors, z = pixel[valid], colors[valid], z[valid]
    # Exact z-buffered point splats, with opaque observed colors. No mesh completion.
    out = np.full((h,w,3),255,dtype='uint8')
    zbuf = np.full((h,w),np.inf)
    order = np.argsort(z)[::-1]
    pixel,colors,z = pixel[order],colors[order],z[order]
    for dx,dy in [(0,0),(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(1,1),(-1,1),(1,-1)]:
        x,y = pixel[:,0]+dx,pixel[:,1]+dy
        # Unique keeps nearest (last far-to-near sorted) at each destination.
        flat=y*w+x
        _, rev=np.unique(flat[::-1],return_index=True)
        take=len(flat)-1-rev
        x,y,zv=x[take],y[take],z[take]
        close=zv<zbuf[y,x]
        x,y,take=x[close],y[close],take[close]
        out[y,x]=colors[take]; zbuf[y,x]=z[take]
    return Image.fromarray(out), dict(yaw=yaw,elevation=elev,center=center.tolist(),scale=float(scale),size=list(size))

sheet=Image.new('RGB',(1500,5*290),'white'); pen=ImageDraw.Draw(sheet)
views=[(-65,12),(-40,18),(0,15),(40,18),(75,12)]
for i,(yaw,elev) in enumerate(views):
    img,_=cloud(slice(None),yaw,elev,(750,270))
    sheet.paste(img,(0,i*290));pen.text((10,i*290+270),f'yaw={yaw}, elev={elev}',fill='black')
    frame=Image.fromarray((rgb[i]*255).round().astype('uint8'))
    sheet.paste(frame.resize((270,270)),(770,i*290))
    frame.save(OUT/f'rgb_{i+1}.png')
    # Recover axial depth from the exported metric cloud in its supplied camera frame.
    local=(d['metric_pts_all'][i]-poses[i,:3,3]) @ poses[i,:3,:3]
    depth=local[...,2]
    np.save(OUT/f'depth_{i+1}.npy',depth)
    v=mask[i]&np.isfinite(depth)&(depth>0)
    lo,hi=np.quantile(depth[v],[0.01,0.99])
    value=np.clip((depth-lo)/(hi-lo),0,1)
    # Monotone grayscale; not confidence and not a new depth-head measurement.
    gray=np.repeat((value[...,None]*220+20),3,axis=-1)
    gray[~v]=255
    depthim=Image.fromarray(gray.astype('uint8'))
    depthim.save(OUT/f'local_depth_{i+1}.png')
    sheet.paste(depthim.resize((270,270)),(1080,i*290))
sheet.save(ROOT/'asset_contact_sheet.png')
shutil.copy2(ASSET/'provenance.json',ROOT/'source_provenance.json')
print('Verified',digest,'RGB range',rgb.min(),rgb.max(),'bounds',p[mask].min(0),p[mask].max(0))

if __name__ == '__main__':
    # Fixed display basis for all increments; selected by view readability, not error.
    meta={}
    for n in [1,2,3,5]:
        im,m=cloud(slice(0,n),-40,18)
        im.save(OUT/f'cloud_first_{n}.png');meta[str(n)]=m
    for i in range(3):
        xy,_=project(p[i][mask[i]],-40,18)
        im,m=cloud(slice(i,i+1),-40,18,(400,260),(xy.min(0),xy.max(0)))
        im.save(OUT/f'global_{i+1}.png')
    (ROOT/'asset_manifest.json').write_text(json.dumps({
        'source':str(source),'sha256':digest,'weight_sha256':json.loads((ASSET/'provenance.json').read_text())['candidate']['weights_sha256'],
        'scene':'hm3d-DoSbsoo4EAg','split':'illustrative training scene; not held-out',
        'point_field':'pts_all (evaluator raw scale/shift-aligned world point-head output)','geometry_camera_policy':'input_both',
        'mask':'stored evaluator masks_all; no extra quality filtering',
        'local_depth':'axial depth derived from metric_pts_all and geometry_camera_poses_c2w',
        'confidence':'not archived; no confidence image fabricated',
        'caveat':'Two/five-view panels are cumulative subsets of a saved five-view causal run. MVSplat prior was fixed from that clip, not recomputed for each prefix.',
        'camera_frustums':'not drawn: intrinsics absent from saved artifact',
        'render':'orthographic z-buffered point splats, observed RGB, white background; no mesh generation/inpainting/ICP',
        'display':meta},ensure_ascii=False,indent=2),encoding='utf-8')
