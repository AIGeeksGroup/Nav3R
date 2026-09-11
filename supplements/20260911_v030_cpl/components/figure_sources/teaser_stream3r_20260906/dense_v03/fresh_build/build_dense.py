"""Uncompressed prediction teaser. The source point set is never decimated.

Rasterization collapses occluded samples per pixel solely for a fast, exact
opaque z-buffer. This is not geometric downsampling: all points are projected.
"""
from pathlib import Path
import argparse, functools, importlib.util, json, math, os, shutil, subprocess, sys
import numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parent
SOURCE=Path(os.environ.get('NAV3R_TEASER_SOURCE_ROOT',str(ROOT.parent))).resolve()
DENSE=Path(os.environ.get('NAV3R_DENSE_DATA_ROOT',str(ROOT/'data'))).resolve()
spec=importlib.util.spec_from_file_location('scene_style',SOURCE/'refined_v02/build_refined.py')
b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
b.ROOT=ROOT;b.OUT=ROOT/'deliverables'
MANIFEST=json.loads((DENSE/'manifest.json').read_text())
assert MANIFEST['all_navigation_outputs_exactly_reproduced']
POINTS=None;RGB=None;ENDS=None
HULLFILE=Path(os.environ.get('NAV3R_DENSE_HULL_FILE',str(ROOT/'framing_hulls.npz')))
with np.load(HULLFILE) as h:HULLS={int(k.split('_')[-1]):h[k] for k in h.files}

def load():
    global POINTS,RGB,ENDS
    if POINTS is not None:return
    points=[];colors=[];ends=[];total=0
    for row in MANIFEST['rows']:
        with np.load(DENSE/row['file']) as d:
            points.append(d['points']);colors.append(d['colors']);total+=len(d['points']);ends.append(total)
    POINTS=np.concatenate(points);RGB=np.concatenate(colors);ENDS=ends
    print('DENSE_POINTS',len(POINTS),flush=True)

def cloud(i):
    load();return POINTS[:ENDS[i]],RGB[:ENDS[i]]

def fitting(i,size,yaw,elev,scale=None,pad=20):
    # Hulls are only the mathematically exact support set for view bounds.
    p=HULLS[i] if i in HULLS else cloud(i)[0]
    q=p@b.basis(yaw,elev).T;lo=q.min(0);hi=q.max(0)
    if scale is None:scale=min((size[0]-2*pad)/(hi[0]-lo[0]),(size[1]-2*pad)/(hi[1]-lo[1]))
    return (lo+hi)/2,scale

def render(i,size,yaw=270,elev=18,framing=None,ss=2,radius=.004,cameras=False):
    mid,scale=framing or fitting(i,size,yaw,elev)
    p,c=cloud(i);w,h=size[0]*ss,size[1]*ss
    q=p@b.basis(yaw,elev).astype(np.float32).T
    xy=np.rint(((q[:,:2]-np.asarray(mid[:2],np.float32))*scale+np.array(size,np.float32)/2)*ss).astype(np.int32)
    z=q[:,2]
    radius=.004 # 4mm world-space point primitives; no inflated navigation voxels.
    r=max(.75*ss,radius*scale*ss);rr=math.ceil(r)
    good=(xy[:,0]>=rr)&(xy[:,0]<w-rr)&(xy[:,1]>=rr)&(xy[:,1]<h-rr)
    xy,z,c=xy[good],z[good],c[good]
    flat=xy[:,1]*w+xy[:,0]
    depth=np.full(h*w,np.inf,np.float32);base_rgb=np.full((h*w,3),255,np.uint8)
    np.minimum.at(depth,flat,z)
    mask=z<=depth[flat]
    base_rgb[flat[mask]]=c[mask]
    depth=depth.reshape(h,w);base_rgb=base_rgb.reshape(h,w,3)
    outdepth=np.full((h,w),np.inf,np.float32);out=np.full((h,w,3),255,np.uint8)
    for dy in range(-rr,rr+1):
        for dx in range(-rr,rr+1):
            if dx*dx+dy*dy>r*r:continue
            sy=slice(max(0,-dy),min(h,h-dy));sx=slice(max(0,-dx),min(w,w-dx))
            ty=slice(max(0,dy),min(h,h+dy));tx=slice(max(0,dx),min(w,w+dx))
            src=depth[sy,sx];dst=outdepth[ty,tx];take=src<dst
            dst[take]=src[take];out[ty,tx][take]=base_rgb[sy,sx][take]
    im=Image.fromarray(out)
    if cameras:
        draw=ImageDraw.Draw(im)
        for j in sorted(set([0,i])):
            verts,_=b.project(b.old.frustum(j),size,yaw,elev,mid,scale);verts*=ss
            col=b.ACCENTS[0] if j==0 else b.ACCENTS[2]
            for a,k in [(0,1),(0,2),(0,3),(0,4),(1,2),(2,3),(3,4),(4,1)]:draw.line([tuple(verts[a]),tuple(verts[k])],fill=col,width=ss)
    if ss>1:im=im.resize(size,Image.Resampling.LANCZOS)
    return im,dict(index=i,yaw=yaw,elev=elev,mid=np.asarray(mid).tolist(),scale=float(scale),size=size,
       input_points=len(p),projected_in_view=int(good.sum()),supersampling=ss,point_radius_m=radius,
       geometry_decimation=False,navigation_compression=False)

def movie_framing():
    p=HULLS[39];center=(p.min(0)+p.max(0))/2
    ext=[(p-center)@b.basis(a,e).T for a in np.linspace(256,284,29) for e in [18,24]]
    lo=np.min([q.min(0) for q in ext],axis=0);hi=np.max([q.max(0) for q in ext],axis=0)
    scale=min(1750/(hi[0]-lo[0]),825/(hi[1]-lo[1]))
    return center,scale,(lo[:2]+hi[:2])/2

ORIGINAL_FIGURE=b.base.Figure
class DenseFigure(ORIGINAL_FIGURE):
    def __init__(self,*a,**kw):
        b.base.H=746
        super().__init__(*a,**kw)
    def text(self,x,y,en,*a,**kw):
        if kw.get('id')=='identity':
            en='ZPlusM dense reconstruction  |  HM3D';kw['size']=25
        if kw.get('id')=='provenance':
            en='Dense outputs, before navigation compression';kw['size']=24
        if kw.get('id')=='memory':
            en='Bounded feature cache: anchor + recent views';kw['size']=24
        return super().text(x,y,en,*a,**kw)
    def path(self,cmd,*a,**kw):
        if str(kw.get('id','')).startswith('camera-'):kw['sw']=1.8
        return super().path(cmd,*a,**kw)
    def save(self,out,name):
        self.text(760,726,'RGB-D calibration; simulator poses',size=24,anchor='middle',color=b.MUTED,id='metric-boundary')
        return super().save(out,name)

b.cloud=cloud;b.fitting=fitting;b.render=render
b.movie_framing_cached=functools.lru_cache(maxsize=1)(movie_framing)
b.base.Figure=DenseFigure
def compose(i,yaw=270,elev=18,phase='stream',frame_index=None,ss=2):
    W,H=1920,1080
    center,scale,offset=b.movie_framing_cached()
    mid=center@b.basis(yaw,elev).T;mid[:2]+=offset
    scene,rec=render(i,(1860,900),yaw,elev,(mid,scale),ss=ss,cameras=True)
    im=Image.new('RGB',(W,H),'white');im.paste(scene,(30,19));d=ImageDraw.Draw(im)
    d.text((45,30),'ZPlusM',font=b.movie_font(37,True),fill=b.INK)
    d.text((240,39),'Dense reconstruction',font=b.movie_font(26),fill=b.MUTED)
    d.text((1875,36),'HM3D simulation',font=b.movie_font(24),fill=b.MUTED,anchor='ra')
    x,y=45,770;iw,ih=320,180
    rgb=Image.open(b.DATA/'observations'/f'rgb_{i:03d}.png').convert('RGB').resize((iw,ih),Image.Resampling.LANCZOS)
    im.paste(rgb,(x,y));d.rectangle((x,y,x+iw,y+ih),outline='#CBD5DB',width=1)
    d.text((x,y-31),'RGB-D input',font=b.movie_font(23),fill=b.INK)
    d.text((x+iw,y+10),f'{i+1:02d} / 40',font=b.movie_font(20,True),fill='white',anchor='ra',stroke_width=1,stroke_fill=b.INK)
    d.text((1875,970),'Before navigation compression',font=b.movie_font(25),fill=b.INK,anchor='ra')
    if phase=='stream' and not b.ROWS[i]['accepted']:d.text((x,967),'Geometry retained',font=b.movie_font(20),fill=b.ACCENTS[0])
    for k in range(40):
        xx=45+k*46;fill=b.ACCENTS[2] if k<=i else '#E4EAED'
        d.rounded_rectangle((xx,1007,xx+39,1011),radius=2,fill=fill)
    d.text((45,1035),'RGB-D-calibrated predictions; simulator poses',font=b.movie_font(20),fill=b.MUTED)
    d.text((1875,1035),'Qualitative sequence / edited playback',font=b.movie_font(20),fill=b.MUTED,anchor='ra')
    return im,rec
b.compose_movie=compose

def static(n,yaw,elev):
    b.static(n,yaw,elev)
    work=ROOT/f'round_{n:02d}'
    import xml.etree.ElementTree as ET
    ns='http://www.w3.org/2000/svg';ET.register_namespace('',ns)
    p=work/'nav3r_teaser_refined.svg';tree=ET.parse(p);root=tree.getroot()
    root.find('{'+ns+'}title').text='ZPlusM dense reconstruction before navigation compression'
    root.find('{'+ns+'}desc').text='Original accepted metric-calibrated ZPlusM predictions, without navigation voxelization or point cap. All source points are projected. RGB-D conditioning and simulator poses. Camera sequence in a navigation scene; not a policy rollout. Vector labels and geometric structure, real-image insets.'
    tree.write(p,encoding='unicode')
    from pypdf import PdfReader,PdfWriter
    pdf=work/'nav3r_teaser_refined.pdf';r=PdfReader(pdf);w=PdfWriter();w.clone_document_from_reader(r)
    w.add_metadata({'/Title':'ZPlusM dense reconstruction before navigation compression',
       '/Subject':'Uncompressed accepted model predictions, current RGB-D conditioning, simulator poses; qualitative camera sequence in HM3D'})
    with pdf.open('wb') as f:w.write(f)

def animate():
    b.OUT.mkdir(exist_ok=True)
    sys.path.insert(0,'D:/Desktop/Nav3R/tools/teaser_runtime');import imageio_ffmpeg
    ff=imageio_ffmpeg.get_ffmpeg_exe();fps=30;W,H=1920,1080
    plan=[(39,270,18,'preview',1)]*36
    for k in range(12):plan.append((39,270,18,'fade-out',1-(k+1)/12))
    plan.extend([(0,270,18,'replay',0)]*9)
    for k in range(12):plan.append((0,270,18,'fade-in',(k+1)/12))
    plan.extend([(0,270,18,'stream',1)]*24)
    for i in range(1,40):plan.extend([(i,270,18,'stream',1)]*10)
    plan.extend([(39,270,18,'orbit',1)]*15)
    for k in range(180):
        t=(k+1)/180
        plan.append((39,270+14*math.sin(2*math.pi*t)*math.sin(math.pi*t)**2,18+6*math.sin(math.pi*t)**2,'orbit',1))
    plan.extend([(39,270,18,'preview',1)]*18)
    video=b.OUT/'zplusm_dense_teaser.mp4'
    cmd=[ff,'-y','-f','rawvideo','-vcodec','rawvideo','-s',f'{W}x{H}','-pix_fmt','rgb24','-r',str(fps),'-i','-',
         '-an','-c:v','libx264','-crf','17','-preset','fast','-pix_fmt','yuv420p','-movflags','+faststart',str(video)]
    log=(ROOT/'encode.log').open('wb');proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stderr=log)
    cache={};samples=[];manifest=[];render_records=[]
    try:
        for n,(i,a,e,phase,alpha) in enumerate(plan):
            mode='orbit' if phase=='orbit' else 'stream';key=(i,round(a,6),round(e,6),mode)
            if key not in cache:
                im,rec=compose(i,a,e,mode)
                if len(cache)>42:cache.clear()
                cache[key]=im;render_records.append(dict(frame=n,**rec))
            im=cache[key]
            if phase in ['fade-in','fade-out','replay']:
                white=Image.new('RGB',(W,H),'white');d=ImageDraw.Draw(white)
                d.text((45,30),'ZPlusM',font=b.movie_font(37,True),fill=b.INK)
                d.text((W/2,H/2),'Replay: 40 RGB-D observations',font=b.movie_font(32),fill=b.MUTED,anchor='mm')
                im=Image.blend(white,im,alpha)
            proc.stdin.write(im.tobytes())
            manifest.append(dict(frame=n,source_view=i+1,dense_points=int(ENDS[i]),phase=phase,yaw=a,elev=e,alpha=alpha))
            if n in [0,69,163,263,383,473,543,603,695]:samples.append(im.resize((768,432),Image.Resampling.LANCZOS))
            if n%60==0:print('FRAME',n,'/',len(plan),flush=True)
    finally:proc.stdin.close()
    code=proc.wait();log.close()
    if code:raise RuntimeError((ROOT/'encode.log').read_text(errors='replace'))
    palette=ROOT/'gif_palette.png';filt='fps=15,scale=1280:-1:flags=lanczos'
    subprocess.run([ff,'-y','-i',str(video),'-vf',filt+',palettegen=max_colors=256:stats_mode=full','-frames:v','1',str(palette)],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    subprocess.run([ff,'-y','-i',str(video),'-i',str(palette),'-lavfi',filt+'[v];[v][1:v]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle',
       '-loop','0',str(b.OUT/'zplusm_dense_teaser.gif')],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    sheet=Image.new('RGB',(1536,432*math.ceil(len(samples)/2)),'white')
    for j,im in enumerate(samples):sheet.paste(im,((j%2)*768,(j//2)*432))
    sheet.save(ROOT/'motion_contact.png')
    (ROOT/'animation_manifest.json').write_text(json.dumps(dict(frames=len(plan),fps=fps,duration_seconds=len(plan)/fps,
       resolution=[W,H],gif_resolution=[1280,720],gif_fps=15,source='uncompressed accepted prediction prefixes',
       geometry_interpolation=False,point_decimation=False,plan=manifest,renders=render_records),indent=2))
    print('COMPLETE',len(plan)/fps,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['explore','static','poster','animate']);ap.add_argument('--round',type=int,default=1)
    ap.add_argument('--yaw',type=float,default=270);ap.add_argument('--elev',type=float,default=18);a=ap.parse_args()
    if a.action=='static':static(a.round,a.yaw,a.elev)
    elif a.action=='explore':b.explore()
    elif a.action=='poster':b.poster()
    else:animate()
