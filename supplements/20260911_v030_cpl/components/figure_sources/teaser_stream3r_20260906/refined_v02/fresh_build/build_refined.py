"""Scene-first teaser from unchanged CC-STream3R prediction snapshots.

All point coordinates/colors are original. Round splats and supersampling are
display operations, not reconstructed surfaces. Camera basis is right-handed:
right cross down points into the scene; the nearest positive camera-depth wins.
"""
from pathlib import Path
import argparse, functools, hashlib, importlib.util, json, math, os, shutil, subprocess, sys
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parent
SOURCE=Path(os.environ.get('NAV3R_TEASER_SOURCE_ROOT',str(ROOT.parent))).resolve()
DATA=SOURCE/'data'
OUT=ROOT/'deliverables'
spec=importlib.util.spec_from_file_location('original',SOURCE/'build_teaser.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
base=old.base
POSES=old.POSES
INK='#253744'; MUTED='#667883'; RULE='#D9E1E5'
ACCENTS=['#B77843','#368F85','#286A97']
ROWS=json.loads((DATA/'inference.json').read_text())['rows']
POPPLER='C:/Users/12844/.cache/codex-runtimes/codex-primary-runtime/dependencies/native/poppler/Library/bin/pdftoppm.exe'

@functools.lru_cache(maxsize=40)
def cloud(i):
    with np.load(DATA/'predictions'/f'cloud_{i:03d}.npz') as d:
        return d['points'], d['colors']

def basis(yaw,elev):
    a,e=np.deg2rad([yaw,elev])
    right=np.array([np.cos(a),0,-np.sin(a)])
    outward=np.array([np.sin(a)*np.cos(e),np.sin(e),np.cos(a)*np.cos(e)])
    down=np.cross(right,outward)
    result=np.stack([right,down,-outward])
    assert np.allclose(np.cross(result[0],result[1]),result[2])
    assert np.linalg.det(result)>0.99999
    return result

def fitting(i,size,yaw,elev,scale=None,pad=20):
    q=cloud(i)[0]@basis(yaw,elev).T
    lo=q.min(0);hi=q.max(0)
    if scale is None:scale=min((size[0]-2*pad)/(hi[0]-lo[0]),(size[1]-2*pad)/(hi[1]-lo[1]))
    return (lo+hi)/2,scale

def project(points,size,yaw,elev,mid,scale):
    q=points@basis(yaw,elev).T
    return (q[:,:2]-mid[:2])*scale+np.array(size)/2,q[:,2]

def render(i,size,yaw=250,elev=18,framing=None,ss=2,radius=.014,cameras=False):
    """Z-buffer circular point primitives, no denoising, meshing, or color edits."""
    mid,scale=framing or fitting(i,size,yaw,elev)
    p,c=cloud(i);xy,z=project(p,size,yaw,elev,mid,scale)
    xy=np.rint(xy*ss).astype(np.int32);w,h=int(size[0]*ss),int(size[1]*ss)
    r=max(.85*ss,radius*scale*ss)
    offsets=[(dx,dy) for dy in range(-math.ceil(r),math.ceil(r)+1)
             for dx in range(-math.ceil(r),math.ceil(r)+1) if dx*dx+dy*dy<=r*r]
    # Project all points. Only ordinary off-canvas clipping is possible.
    ok=(xy[:,0]>=math.ceil(r))&(xy[:,0]<w-math.ceil(r))&(xy[:,1]>=math.ceil(r))&(xy[:,1]<h-math.ceil(r))
    xy,z,c=xy[ok],z[ok],c[ok]
    depth=np.full(h*w,np.inf,np.float32);rgb=np.full((h*w,3),255,np.uint8)
    center=xy[:,1]*w+xy[:,0]
    for dx,dy in offsets:np.minimum.at(depth,center+dy*w+dx,z)
    for dx,dy in offsets:
        f=center+dy*w+dx;visible=z<=depth[f]+1e-7
        rgb[f[visible]]=c[visible]
    im=Image.fromarray(rgb.reshape(h,w,3))
    if cameras:
        draw=ImageDraw.Draw(im)
        for j in sorted(set([0,i])):
            q,_=project(old.frustum(j),size,yaw,elev,mid,scale);q*=ss
            col=ACCENTS[0] if j==0 else ACCENTS[2]
            for a,b in [(0,1),(0,2),(0,3),(0,4),(1,2),(2,3),(3,4),(4,1)]:
                draw.line([tuple(q[a]),tuple(q[b])],fill=col,width=ss)
    if ss>1:im=im.resize(size,Image.Resampling.LANCZOS)
    return im,dict(index=i,yaw=yaw,elev=elev,mid=np.asarray(mid).tolist(),scale=float(scale),size=size,
                   input_points=len(p),projected_in_view=int(ok.sum()),supersampling=ss,point_radius_m=radius)

def explore():
    sheet=Image.new('RGB',(1800,1050),'white');d=ImageDraw.Draw(sheet)
    for j,(a,e) in enumerate([(a,e) for e in [5,18,32] for a in [210,230,250,270,290]]):
        im,rec=render(39,(360,320),a,e,ss=2)
        x=(j%5)*360;y=(j//5)*350;sheet.paste(im,(x,y))
        d.text((x+8,y+322),f'{a} / {e}',fill=INK,font=old.font(22))
    sheet.save(ROOT/'correct_camera_candidates.png')

def save_figure(s,work,records):
    s.save(work,'nav3r_teaser_refined')
    svg=work/'nav3r_teaser_refined.svg'
    ns='http://www.w3.org/2000/svg';ET.register_namespace('',ns)
    tree=ET.parse(svg);root=tree.getroot();root.find('{'+ns+'}title').text='CC-STream3R: streaming reconstruction on our HM3D sequence'
    root.find('{'+ns+'}desc').text='Editable vector labels, temporal links and cache symbols with original RGB and rendered real cumulative model predictions. RGB-D metric calibration and simulator poses. No geometric completion. Feature cache is bounded; accepted geometry persists.'
    defs=root.find('{'+ns+'}defs')
    for j,col in enumerate(ACCENTS):
        m=ET.SubElement(defs,'{'+ns+'}marker',dict(id=f'time-arrow-{j}',markerWidth='6.4',markerHeight='4.8',refX='6.1',refY='2.4',markerUnits='userSpaceOnUse',orient='auto'))
        ET.SubElement(m,'{'+ns+'}path',{'d':'M0 0L6.4 2.4L0 4.8Z','fill':col})
        for el in root.iter():
            if el.get('marker-end') and el.get('stroke')==col:el.set('marker-end',f'url(#time-arrow-{j})')
    tree.write(svg,encoding='unicode')
    from pypdf import PdfReader,PdfWriter
    pdf=work/'nav3r_teaser_refined.pdf';r=PdfReader(pdf);w=PdfWriter();w.clone_document_from_reader(r)
    w.add_metadata({'/Title':'CC-STream3R: streaming reconstruction in HM3D',
                    '/Subject':'Real RGB-D-calibrated predictions in simulator coordinates; qualitative sequence; hybrid vector figure'})
    with pdf.open('wb') as f:w.write(f)
    for suffix,width in [('',1520),('_column',480),('_print',2100)]:
        subprocess.run([POPPLER,'-png','-singlefile','-scale-to-x',str(width),'-scale-to-y','-1',str(pdf),str(work/('nav3r_teaser_refined'+suffix))],check=True)
    (work/'render_manifest.json').write_text(json.dumps(records,indent=2))
    run=subprocess.run([sys.executable,'-X','utf8',str(SOURCE.parents[2]/'.agents/skills/ts-figure-svg/scripts/audit_svg.py'),str(svg),
                        '--json',str(work/'skill_audit.json')],capture_output=True,text=True,encoding='utf8')
    (work/'skill_audit.stdout.txt').write_text(run.stdout+run.stderr,encoding='utf8')

def static(round_no,yaw,elev):
    work=ROOT/f'round_{round_no:02d}';work.mkdir(parents=True,exist_ok=True)
    assets=work/'assets';assets.mkdir(exist_ok=True)
    base.W=1520;base.H=710
    s=base.Figure(False)
    s.text(20,26,'RGB-D observations',size=25,bold=True,color=INK,id='input-stream')
    s.text(1500,26,'CC-STream3R  |  HM3D simulation',size=23,anchor='end',color=MUTED,id='identity')
    ids=[0,3,7,15,27,39];xs=[24+j*248 for j in range(6)]
    s.rect(18,40,1484,153,'#22323E',None,r=3,id='filmstrip')
    for j,i in enumerate(ids):
        x=xs[j];col=ACCENTS[0 if i==0 else 1 if i<=7 else 2]
        s.image(DATA/'observations'/f'rgb_{i:03d}.png',x,50,232,130.5,f'observation-{i+1}')
        s.rect(x,181,232,3,col,None,id=f'view-time-{i+1}')
        # Film material is an understated boundary, not a row of decorative icons.
        for k in range(7):
            s.rect(x+10+k*32,43,16,3,'#E7ECEF',None,id=f'film-top-{j}-{k}')
            s.rect(x+10+k*32,188,16,3,'#E7ECEF',None,id=f'film-bottom-{j}-{k}')
        s.text(x+116,220,f'View {i+1}',size=23,anchor='middle',color=col,id=f'view-label-{i+1}')
    # Three growing extents share one orientation and pixels/metre; only layout translation differs.
    regions=[(10,224,302,380),(320,224,448,380),(776,224,734,380)]
    stageids=[0,7,39]
    scale=min(fitting(i,(w,h),yaw,elev,pad=7)[1] for i,(x,y,w,h) in zip(stageids,regions))
    records=[]
    for k,(i,(x,y,w,h)) in enumerate(zip(stageids,regions)):
        mid,_=fitting(i,(w,h),yaw,elev,scale=scale)
        im,rec=render(i,(w*3,h*3),yaw,elev,framing=(mid,scale*3),ss=2,radius=.014)
        path=assets/f'cloud_{i+1}.png';im.save(path)
        s.image(path,x,y,w,h,f'cloud-stage-{i+1}')
        # Native camera glyphs faithfully project the actual sensor poses.
        for j in sorted(set([0,i])):
            q,_=project(old.frustum(j),(w,h),yaw,elev,mid,scale);q+=[x,y]
            for a,b in [(0,1),(0,2),(0,3),(0,4),(1,2),(2,3),(3,4),(4,1)]:
                s.line([tuple(q[a]),tuple(q[b])],color=ACCENTS[k],sw=1.5,id=f'camera-{k}-{j}-{a}-{b}')
        cx=x+w/2;start=xs[ids.index(i)]+116
        # Stage titles below the render leave its sparse upper extent unobstructed.
        s.path([('M',start,227),('C',start,245,cx,238,cx,256)],color=ACCENTS[k],sw=2,arrow=True,id=f'input-output-{k}')
        s.text(cx,631,f'After view {i+1}',size=26,bold=True,color=ACCENTS[k],anchor='middle',id=f'stage-label-{k}')
        tx=cx-77
        for j in range(6):
            color=(ACCENTS[0] if j==0 else ACCENTS[k]) if j<min(6,sum(r['accepted'] for r in ROWS[:i+1])) else '#E7EDF0'
            s.rect(tx+j*27,647,20,16,color,None,r=2,id=f'cache-{k}-{j}')
        s.rect(tx-7,641,169,29,None,RULE,r=5,sw=1,id=f'cache-boundary-{k}')
        records.append(rec)
    s.text(20,699,'Feature cache: anchor + recent views',size=22,color=INK,id='memory')
    s.text(1500,699,'RGB-D-calibrated predictions; simulator poses',size=22,anchor='end',color=MUTED,id='provenance')
    save_figure(s,work,records)
    print(str(work),flush=True)

def movie_font(size,bold=False):
    return ImageFont.truetype('C:/Windows/Fonts/'+('arialbd.ttf' if bold else 'arial.ttf'),size)

def movie_framing():
    # Fixed world centre and one scale across the entire orbit, no auto-fit breathing.
    p=cloud(39)[0]
    center=(p.min(0)+p.max(0))/2
    offsets=[]
    for a,e in [(a,e) for a in np.linspace(256,284,29) for e in [18,24]]:
        offsets.append((p-center)@basis(a,e).T)
    lo=np.min([q.min(0) for q in offsets],axis=0);hi=np.max([q.max(0) for q in offsets],axis=0)
    scale=min(1750/(hi[0]-lo[0]),825/(hi[1]-lo[1]))
    return center,scale,(lo[:2]+hi[:2])/2

def compose_movie(i,yaw=270,elev=18,phase='stream',frame_index=None,ss=2):
    W,H=1920,1080
    center,scale,offset=movie_framing_cached()
    mid=center@basis(yaw,elev).T
    mid[:2]+=offset
    scene,rec=render(i,(1860,900),yaw,elev,(mid,scale),ss=ss,radius=.013,cameras=True)
    im=Image.new('RGB',(W,H),'white');im.paste(scene,(30,19));d=ImageDraw.Draw(im)
    d.text((45,30),'CC-STream3R',font=movie_font(37,True),fill=INK)
    d.text((1875,36),'HM3D simulation',font=movie_font(24),fill=MUTED,anchor='ra')
    # The observation inset sits in the clear margin, leaving the reconstruction dominant.
    x,y=45,770; iw,ih=320,180
    rgb=Image.open(DATA/'observations'/f'rgb_{i:03d}.png').convert('RGB').resize((iw,ih),Image.Resampling.LANCZOS)
    im.paste(rgb,(x,y));d.rectangle((x,y,x+iw,y+ih),outline='#CBD5DB',width=1)
    d.text((x,y-31),'RGB-D input',font=movie_font(23),fill=INK)
    d.text((x+iw,y+10),f'{i+1:02d} / 40',font=movie_font(20,True),fill='white',anchor='ra',stroke_width=1,stroke_fill=INK)
    # No claim of navigation, localization, or measured throughput.
    label='Reconstructed scene' if phase=='preview' else 'Final reconstruction' if phase=='orbit' else 'Streaming reconstruction'
    d.text((1875,970),label,font=movie_font(25),fill=INK,anchor='ra')
    if phase=='stream' and not ROWS[i]['accepted']:
        d.text((x,967),'Geometry retained',font=movie_font(20),fill=ACCENTS[0])
    for k in range(40):
        xx=45+k*46;fill=ACCENTS[2] if k<=i else '#E4EAED'
        d.rounded_rectangle((xx,1007,xx+39,1011),radius=2,fill=fill)
    d.text((45,1035),'RGB-D-calibrated predictions; simulator poses',font=movie_font(20),fill=MUTED)
    d.text((1875,1035),'Qualitative sequence / edited playback',font=movie_font(20),fill=MUTED,anchor='ra')
    return im,rec

movie_framing_cached=functools.lru_cache(maxsize=1)(movie_framing)

def poster():
    im,rec=compose_movie(39)
    im.save(ROOT/'animation_layout_02.png')
    (ROOT/'animation_camera.json').write_text(json.dumps(rec,indent=2))

def animate():
    """Discrete real reconstruction states, then a continuous display-camera orbit.

    Final scene first is a explicitly labelled preview, followed by an editorial
    white dissolve and sequence replay. No blended intermediate geometry or RGB
    observations are presented as model outputs. The last pose matches the first.
    """
    OUT.mkdir(exist_ok=True)
    sys.path.insert(0,'D:/Desktop/Nav3R/tools/teaser_runtime')
    import imageio_ffmpeg
    ff=imageio_ffmpeg.get_ffmpeg_exe();fps=30;W,H=1920,1080
    plan=[]
    plan.extend([(39,270,18,'preview',1)]*36)
    # Dissolve to an explicit replay separator instead of an abrupt reset.
    for k in range(12):plan.append((39,270,18,'fade-out',1-(k+1)/12))
    plan.extend([(0,270,18,'replay',0)]*9)
    for k in range(12):plan.append((0,270,18,'fade-in',(k+1)/12))
    plan.extend([(0,270,18,'stream',1)]*24)
    for i in range(1,40):plan.extend([(i,270,18,'stream',1)]*10)
    plan.extend([(39,270,18,'orbit',1)]*15)
    # One smooth closed oscillation; fixed centre and scale, not per-angle fitting.
    for k in range(180):
        t=(k+1)/180;phase=2*math.pi*t
        yaw=270+14*math.sin(phase)*math.sin(math.pi*t)**2
        elev=18+6*math.sin(math.pi*t)**2
        plan.append((39,yaw,elev,'orbit',1))
    plan.extend([(39,270,18,'preview',1)]*18)
    path=OUT/'nav3r_teaser_refined.mp4'
    cmd=[ff,'-y','-f','rawvideo','-vcodec','rawvideo','-s',f'{W}x{H}','-pix_fmt','rgb24','-r',str(fps),'-i','-',
         '-an','-c:v','libx264','-crf','17','-preset','fast','-pix_fmt','yuv420p','-movflags','+faststart',str(path)]
    log=(ROOT/'encode.log').open('wb');proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stderr=log)
    cached={};samples=[];manifest=[]
    try:
        for n,(i,a,e,phase,opacity) in enumerate(plan):
            mode='preview' if phase in ['preview','fade-out'] else 'orbit' if phase=='orbit' else 'stream'
            key=(i,round(a,6),round(e,6),mode)
            if key not in cached:
                im,rec=compose_movie(i,a,e,mode)
                if len(cached)>45:cached.clear()
                cached[key]=im
            im=cached[key]
            if phase in ['fade-in','fade-out','replay']:
                overlay=Image.new('RGB',(W,H),'white');dd=ImageDraw.Draw(overlay)
                dd.text((45,30),'CC-STream3R',font=movie_font(37,True),fill=INK)
                dd.text((W/2,H/2),'Replay: 40 RGB-D observations',font=movie_font(32),fill=MUTED,anchor='mm')
                im=Image.blend(overlay,im,opacity)
            proc.stdin.write(im.tobytes())
            manifest.append({'frame':n,'source_snapshot':i,'phase':phase,'yaw':a,'elevation':e,'editorial_opacity':opacity})
            if n in [0,69,103,163,263,363,473,533,593,653,695]:
                samples.append((n,im.resize((768,432),Image.Resampling.LANCZOS)))
            if n%60==0:print('FRAME',n,'/',len(plan),flush=True)
    finally:proc.stdin.close()
    code=proc.wait();log.close()
    if code:raise RuntimeError((ROOT/'encode.log').read_text(errors='replace'))
    # GIF from the encoded movie with one global palette, deterministic ordered
    # dithering and 15fps. It inherits exactly the same timeline as the MP4.
    palette=ROOT/'gif_palette.png'
    filt='fps=15,scale=1280:-1:flags=lanczos'
    subprocess.run([ff,'-y','-i',str(path),'-vf',filt+',palettegen=max_colors=256:stats_mode=full','-frames:v','1',str(palette)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=True)
    subprocess.run([ff,'-y','-i',str(path),'-i',str(palette),'-lavfi',filt+'[v];[v][1:v]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle',
                    '-loop','0',str(OUT/'nav3r_teaser_refined.gif')],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=True)
    sheet=Image.new('RGB',(1536,432*math.ceil(len(samples)/2)),'white')
    for j,(n,im) in enumerate(samples):sheet.paste(im,((j%2)*768,(j//2)*432))
    sheet.save(ROOT/'motion_contact.png')
    (ROOT/'animation_manifest.json').write_text(json.dumps({'fps':fps,'resolution':[W,H],'frames':len(plan),'duration_seconds':len(plan)/fps,
         'gif_fps':15,'gif_resolution':[1280,720],'fixed_center_scale':True,'source_arrays_changed':False,
         'novel_geometry_interpolation':False,'reset':'explicit editorial replay separator','plan':manifest},indent=2))
    print('COMPLETE',len(plan)/fps,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['explore','static','poster','animate']);ap.add_argument('--round',type=int,default=1)
    ap.add_argument('--yaw',type=float,default=270);ap.add_argument('--elev',type=float,default=18);a=ap.parse_args()
    if a.action=='explore':explore()
    elif a.action=='poster':poster()
    elif a.action=='animate':animate()
    else:static(a.round,a.yaw,a.elev)
