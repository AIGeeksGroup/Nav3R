"""Data-driven teaser. RGB/point insets are real; labels and structure are native SVG/PDF."""
from pathlib import Path
import argparse, hashlib, importlib.util, json, math, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'; OUT=ROOT/'deliverables'; OUT.mkdir(exist_ok=True)
spec=importlib.util.spec_from_file_location('vector_scene',ROOT.parent/'figure_candidates/v025_reconstruction_faithful_001/draw_faithful.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
base.W=1520; base.H=700
INK='#263744'; MUTED='#657783'; PALE='#D8E0E5'
COLORS=['#D88A43','#369786','#3D77B1']
OBS=json.loads((DATA/'observations.json').read_text())
POSES=np.load(DATA/'camera_poses.npz')['poses']

def font(size,bold=False):return ImageFont.truetype('C:/Windows/Fonts/'+('timesbd.ttf' if bold else 'times.ttf'),size)

def load_cloud(i):
    with np.load(DATA/'predictions'/f'cloud_{i:03d}.npz') as d:return d['points'],d['colors']

def basis(yaw,elev):
    a,e=np.deg2rad([yaw,elev])
    return np.array([[np.cos(a),0,-np.sin(a)],[-np.sin(a)*np.sin(e),-np.cos(e),-np.cos(a)*np.sin(e)],
                     [np.sin(a)*np.cos(e),-np.sin(e),np.cos(a)*np.cos(e)]])

def project(p,size,yaw,elev,center,scale):
    v=(p-center)@basis(yaw,elev).T
    return v[:,:2]*scale+np.array(size)/2,v[:,2]

def framing(size,yaw,elev):
    p,_=load_cloud(39)
    # One common full range for all stages; not per-panel geometry fitting.
    allp=np.concatenate([p,POSES[:,:3,3]])
    b=basis(yaw,elev);q=allp@b.T
    mid=(q.min(0)+q.max(0))/2; center=mid@b
    scale=min((size[0]-44)/np.ptp(q[:,0]),(size[1]-34)/np.ptp(q[:,1]))*.95
    return center,scale

def render_cloud(i,size=(1040,640),yaw=120,elev=25,common=None,cameras=True):
    p,colors=load_cloud(i)
    center,scale=common or framing(size,yaw,elev)
    xy,z=project(p,size,yaw,elev,center,scale);pix=np.rint(xy).astype(int)
    w,h=size;ok=((pix>=3)&(pix<np.array(size)-3)).all(1)
    pix,z,colors=pix[ok],z[ok],colors[ok]
    # Opaque point splats, true z-buffer, original per-point RGB. No geometry completion.
    order=np.argsort(z)[::-1];pix,z,colors=pix[order],z[order],colors[order]
    rgb=np.full((h,w,3),255,np.uint8);depth=np.full((h,w),np.inf)
    radius=1 if w<700 else 2
    offsets=[(dx,dy) for dy in range(-radius,radius+1) for dx in range(-radius,radius+1) if dx*dx+dy*dy<=radius*radius+1]
    for dx,dy in offsets:
        xx,yy=pix[:,0]+dx,pix[:,1]+dy
        _,rev=np.unique((yy*w+xx)[::-1],return_index=True);sel=len(xx)-1-rev
        sel=sel[z[sel]<depth[yy[sel],xx[sel]]]
        rgb[yy[sel],xx[sel]]=colors[sel];depth[yy[sel],xx[sel]]=z[sel]
    im=Image.fromarray(rgb)
    if cameras:
        d=ImageDraw.Draw(im)
        for j in sorted(set([0,max(0,i//2),i])):
            verts=frustum(j)
            q,_=project(verts,size,yaw,elev,center,scale)
            for a,b in [(0,1),(0,2),(0,3),(0,4),(1,2),(2,3),(3,4),(4,1)]:
                d.line([tuple(q[a]),tuple(q[b])],fill=COLORS[min(2,j*3//40)],width=max(1,w//600))
    return im,{'center':center.tolist(),'scale':float(scale),'yaw':yaw,'elev':elev,'size':size}

def frustum(i):
    z=.24;hw=z*math.tan(math.radians(42)/2);hh=hw*360/640
    p=np.array([[0,0,0],[-hw,-hh,-z],[hw,-hh,-z],[hw,hh,-z],[-hw,hh,-z]])
    return p@POSES[i,:3,:3].T+POSES[i,:3,3]

def explore():
    sheet=Image.new('RGB',(1440,3*330),'white');d=ImageDraw.Draw(sheet)
    records=[]
    for j,(yaw,elev) in enumerate([(a,e) for e in [18,35,55] for a in [0,70,140,210]]):
        im,record=render_cloud(39,(360,300),yaw,elev)
        x=(j%4)*360;y=(j//4)*330;sheet.paste(im,(x,y));d.text((x+10,y+304),f'az {yaw} / el {elev}',font=font(20),fill=INK)
        records.append(record)
    sheet.save(ROOT/'view_selection.png')
    (ROOT/'view_selection.json').write_text(json.dumps(records,indent=2))

def static(round_no,yaw,elev):
    work=ROOT/f'round_{round_no:02d}';work.mkdir(exist_ok=True);assets=work/'assets';assets.mkdir(exist_ok=True)
    s=base.Figure(False)
    s.text(28,39,'CC-STream3R',size=32,bold=True,color=INK,id='method-name')
    s.text(285,39,'Streaming RGB-D into persistent 3D geometry',size=27,color=INK,id='message')
    s.text(1492,39,'HM3D simulation',size=23,anchor='end',color=MUTED,id='simulation-label')
    ids=[0,3,7,19,30,39]
    # Filmstrip geometry echoes the reference without reusing any source imagery.
    fy=110;fh=157; x0=28;fw=1464
    s.rect(x0,fy,fw,fh,'#25323D',None,r=3,id='filmstrip')
    for k in range(47):
        x=x0+10+31*k
        for y in [fy+5,fy+fh-10]:s.rect(x,y,14,5,'#F3F5F6',None,id=f'film-perforation-{k}-{y}')
    for j,i in enumerate(ids):
        x=40+j*242; col=COLORS[0 if i==0 else 1 if i<=7 else 2]
        s.image(DATA/'observations'/f'rgb_{i:03d}.png',x,126,230,129.375,f'observation-{i+1}')
        s.rect(x,126,230,129.375,None,col,sw=2.5,id=f'observation-border-{i+1}')
        s.text(x+115,99,f'View {i+1}',size=23,anchor='middle',color=col,id=f'observation-label-{i+1}')
    # Short cue above the strip: depth validity/confidence is supplied alongside RGB.
    s.text(28,72,'RGB sequence with depth / validity / confidence conditioning',size=23,color=MUTED,id='conditioning')
    stages=[0,7,39]; records=[]
    for k,i in enumerate(stages):
        x=28+k*494;col=COLORS[k];cx=x+238
        im,rec=render_cloud(i,(1160,630),yaw,elev,cameras=False)
        path=assets/f'cloud_{i+1}.png';im.save(path)
        bb=s.image(path,x,315,476,258.5,f'cloud-stage-{i+1}')
        # Native camera frustums use exactly the same orthographic transform as the cloud.
        for j in sorted(set([0,i//2,i])):
            q,_=project(frustum(j),(1160,630),yaw,elev,np.array(rec['center']),rec['scale'])
            q=q/np.array([1160,630])*[bb[2],bb[3]]+[bb[0],bb[1]]
            for a,b in [(0,1),(0,2),(0,3),(0,4),(1,2),(2,3),(3,4),(4,1)]:
                s.line([tuple(q[a]),tuple(q[b])],color=col,sw=1.3,id=f'frustum-{k}-{j}-{a}-{b}')
        source_x=40+ids.index(i)*242+115
        s.path([('M',source_x,267),('C',source_x,283,cx,281,cx,290)],color=col,sw=2.5,arrow=True,id=f'input-output-{k}')
        s.text(cx,312,f'After view {i+1}',size=25,anchor='middle',color=col,bold=True,id=f'stage-label-{k}')
        for j in range(6):
            # Anchor plus bounded recent context, NOT every observed frame retained forever.
            tok=(COLORS[0] if j==0 else col) if j<min(6,i+1) else '#E8EDF0'
            s.rect(cx-87+j*29,602,22,20,tok,None,r=2,id=f'cache-{k}-{j}')
        s.rect(cx-94,595,182,34,None,PALE,r=5,sw=1,id=f'cache-boundary-{k}')
        records.append({'view':i+1,'projection':rec,'source':str(DATA/'predictions'/f'cloud_{i:03d}.npz')})
    s.text(760,659,'Bounded feature cache; accepted geometry persists across observations',size=24,anchor='middle',color=INK,id='memory-meaning')
    s.text(760,692,'Predicted depth with RGB-D metric calibration and simulator poses; qualitative camera sequence',size=22,anchor='middle',color=MUTED,id='evidence-boundary')
    s.save(work,'nav3r_teaser')
    # Metadata only: do not copy the old helper's unrelated figure identity.
    svg=work/'nav3r_teaser.svg'
    xml=svg.read_text(encoding='utf-8').replace('CC-STream3R reconstruction: faithful backbone layout','CC-STream3R: real HM3D streaming reconstruction teaser')
    ns='http://www.w3.org/2000/svg';ET.register_namespace('',ns)
    tree=ET.fromstring(xml);defs=tree.find('{'+ns+'}defs')
    for k,col in enumerate(COLORS):
        m=ET.SubElement(defs,'{'+ns+'}marker',{'id':f'temporal-arrow-{k}','markerWidth':'6.4','markerHeight':'4.8',
             'refX':'6.1','refY':'2.4','markerUnits':'userSpaceOnUse','orient':'auto'})
        ET.SubElement(m,'{'+ns+'}path',{'d':'M0 0L6.4 2.4L0 4.8Z','fill':col})
        el=next(v for v in tree if v.get('id')==f'input-output-{k}')
        el.set('marker-end',f'url(#temporal-arrow-{k})')
    svg.write_text(ET.tostring(tree,encoding='unicode'),encoding='utf-8')
    from pypdf import PdfReader,PdfWriter
    pdf=work/'nav3r_teaser.pdf';r=PdfReader(pdf);w=PdfWriter();w.clone_document_from_reader(r)
    w.add_metadata({'/Title':'CC-STream3R: real HM3D streaming reconstruction teaser',
                    '/Subject':'Hybrid vector figure: original RGB-D conditioned model predictions, calibrated in simulator coordinates'})
    with open(pdf,'wb') as stream:w.write(stream)
    (work/'render_manifest.json').write_text(json.dumps(records,indent=2))
    poppler='C:/Users/12844/.cache/codex-runtimes/codex-primary-runtime/dependencies/native/poppler/Library/bin/pdftoppm.exe'
    for suffix,width in [('',1520),('_column',480)]:
        subprocess.run([poppler,'-png','-singlefile','-scale-to-x',str(width),'-scale-to-y','-1',str(work/'nav3r_teaser.pdf'),str(work/('nav3r_teaser'+suffix))],check=True)
    audit=subprocess.run([sys.executable,'-X','utf8',str(ROOT.parents[2]/'.agents/skills/ts-figure-svg/scripts/audit_svg.py'),str(svg),
                         '--json',str(work/'skill_audit.json')],capture_output=True,text=True,encoding='utf-8')
    (work/'skill_audit.stdout.txt').write_text(audit.stdout+audit.stderr,encoding='utf-8')
    print(work,flush=True)

def animate(yaw,elev):
    sys.path.insert(0,'D:/Desktop/Nav3R/tools/teaser_runtime')
    import imageio_ffmpeg
    ff=imageio_ffmpeg.get_ffmpeg_exe()
    W,H=1440,810;FPS=20
    path=OUT/'nav3r_teaser.mp4'
    cmd=[ff,'-y','-f','rawvideo','-vcodec','rawvideo','-s',f'{W}x{H}','-pix_fmt','rgb24','-r',str(FPS),'-i','-',
         '-an','-c:v','libx264','-crf','18','-preset','fast','-pix_fmt','yuv420p','-movflags','+faststart',str(path)]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stderr=subprocess.PIPE)
    inference=json.loads((DATA/'inference.json').read_text());frames=[]
    plan=[]
    # Discrete scientific states; holds and camera motion are display animation, not inference timing.
    for i in range(40):plan += [(i,yaw,elev)]*(16 if i==0 else 7)
    for k in range(100):
        t=k/99;plan.append((39,yaw+18*math.sin(t*2*math.pi),elev+4*math.sin(t*math.pi)))
    plan += [(39,yaw,elev)]*24
    cache={};contact=[]
    try:
        for n,(i,a,e) in enumerate(plan):
            key=(i,round(a,4),round(e,4))
            if key not in cache:
                cloud,rec=render_cloud(i,(1010,600),a,e)
                if len(cache)>42:cache.clear()
                cache[key]=cloud
            im=Image.new('RGB',(W,H),'white');d=ImageDraw.Draw(im)
            d.text((38,24),'CC-STream3R',font=font(39,True),fill=INK)
            d.text((330,32),'Streaming RGB-D into persistent 3D geometry',font=font(29),fill=INK)
            d.line([(38,87),(1402,87)],fill=PALE,width=1)
            im.paste(cache[key],(410,120))
            rgb=Image.open(DATA/'observations'/f'rgb_{i:03d}.png').convert('RGB').resize((350,197),Image.Resampling.LANCZOS)
            im.paste(rgb,(38,185));d.rectangle((38,185,388,382),outline=COLORS[2],width=2)
            d.text((38,140),'Current RGB observation',font=font(26,True),fill=INK)
            d.text((38,407),'Depth + validity + confidence',font=font(24),fill=MUTED)
            d.text((38,452),f'View {i+1:02d} / 40',font=font(30,True),fill=COLORS[2])
            row=inference['rows'][i]
            state='Geometry update accepted' if row['accepted'] else 'Previous geometry retained'
            d.text((38,504),state,font=font(23),fill=COLORS[1] if row['accepted'] else COLORS[0])
            d.text((38,551),'Bounded causal context',font=font(24),fill=INK)
            accepted_so_far=sum(r['accepted'] for r in inference['rows'][:i+1])
            for j in range(6):
                color=(COLORS[0] if j==0 else COLORS[2]) if j<min(6,accepted_so_far) else '#E8EDF0'
                d.rounded_rectangle((38+j*42,593,71+j*42,621),3,fill=color)
            d.text((420,105),'Persistent reconstructed geometry',font=font(27,True),fill=INK)
            if n>=289:d.text((1110,110),'Novel display viewpoint',font=font(22),fill=MUTED)
            d.line([(38,727),(1402,727)],fill=PALE,width=1)
            d.rectangle((38,726,38+1364*(i+1)/40,730),fill=COLORS[2])
            d.text((38,749),'HM3D simulation | RGB-D calibrated predictions in simulator coordinates',font=font(23),fill=MUTED)
            d.text((1402,749),'Qualitative sequence; edited playback',font=font(23),anchor='ra',fill=MUTED)
            proc.stdin.write(im.tobytes())
            if n%2==0:frames.append(im.resize((960,540),Image.Resampling.LANCZOS))
            if n in [0,72,142,212,282,335,400]:contact.append(im.resize((720,405)))
            if n%50==0:print('VIDEO_FRAME',n,len(plan),flush=True)
    finally:proc.stdin.close()
    err=proc.stderr.read().decode(errors='replace');code=proc.wait()
    (ROOT/'video_encode.log').write_text(err)
    if code:raise RuntimeError(err)
    gif=OUT/'nav3r_teaser.gif'
    # A common palette prevents frame-to-frame palette flicker.
    palette=Image.new('RGB',(960,540*5))
    for j,idx in enumerate(np.linspace(0,len(frames)-1,5).astype(int)):palette.paste(frames[idx],(0,j*540))
    palette=palette.quantize(colors=240,method=Image.Quantize.MEDIANCUT)
    pal=[f.quantize(palette=palette,dither=Image.Dither.NONE) for f in frames]
    pal[0].save(gif,save_all=True,append_images=pal[1:],duration=100,loop=0,optimize=True,disposal=1)
    sheet=Image.new('RGB',(1440,405*math.ceil(len(contact)/2)),'white')
    for j,im in enumerate(contact):sheet.paste(im,((j%2)*720,(j//2)*405))
    sheet.save(ROOT/'video_contact.png')
    (ROOT/'animation_manifest.json').write_text(json.dumps({'frames':len(plan),'fps':FPS,'duration_seconds':len(plan)/FPS,
        'resolution':[W,H],'gif_resolution':[960,540],'gif_fps':10,'observations':40,
        'geometry_source':'actual cumulative model output snapshot for each observed input',
        'display_camera_orbit_only_after_last_observation':True,'inference_timing_claim':False},indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['explore','static','animate']);ap.add_argument('--round',type=int,default=1)
    ap.add_argument('--yaw',type=float,default=140);ap.add_argument('--elev',type=float,default=25);a=ap.parse_args()
    if a.action=='explore':explore()
    elif a.action=='static':static(a.round,a.yaw,a.elev)
    else:animate(a.yaw,a.elev)
