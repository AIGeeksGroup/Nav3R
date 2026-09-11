"""Reconstruction-first video layout; immutable scientific renderer and data."""
from pathlib import Path
import argparse, functools, hashlib, json, math, os, subprocess, sys, time
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent
os.environ['NUMBA_CACHE_DIR'] = str(ROOT/'runtime_cache')
sys.path.insert(0, str(SOURCE/'scene_motion_v10'))
import build_v10 as prior
old, v, d, b = prior.old, prior.v, prior.d, prior.b
NAME = 'nav3r_livingroom_motion_v12'
SIZE = (1920, 1080)
MAIN = (32, 160, 1392, 792)
SIDE_X, SIDE_W, SIDE_H = 1488, 392, 221
INK, MUTED, RULE = '#253744', '#627581', '#D7E0E5'
BLUE, ORANGE = '#246A96', '#AF713A'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def snapshot():
    files=set(Path(p) for p in prior.snapshot())
    for root in [SOURCE/'scene_motion_v10/deliverables',SOURCE/'nav3r_teaser_v11/deliverables',old.DATA/'observations']:
        files.update(p for p in root.iterdir() if p.is_file())
    files.update([SOURCE/'scene_motion_v10/build_v10.py',Path(__file__).parent.parent/'scene_reselect_v09/framing_hulls.npz'])
    return {str(p.resolve()):sha(p) for p in sorted(files)}


def protect():
    path=ROOT/'source_before.json'
    if path.exists():assert json.loads(path.read_text())==snapshot(), 'Source changed'
    else:path.write_text(json.dumps(snapshot(),indent=2),encoding='utf8')


@functools.lru_cache(maxsize=1)
def framing_context():
    hull=d.HULLS[old.LAST]
    center=(hull.min(0)+hull.max(0))/2
    # All actual display poses plus dense samples. A fixed world scale lets
    # apparent growth during accumulation come from actual observed geometry.
    poses=list(np.linspace(0,1,1201))+[(k+1)/prior.MOTION_FRAMES for k in range(prior.MOTION_FRAMES)]
    available=np.array(MAIN[2:])/2-24
    scale=float('inf')
    for t in poses:
        yaw,elev,pan=prior.overview_camera(t)
        q=(hull-center)@b.basis(yaw,elev).T
        extent=np.max(np.abs(q[:,:2]-pan),axis=0)
        scale=min(scale,float(np.min(available/extent)))
    return center,scale


def framing(t):
    yaw,elev,pan=prior.overview_camera(t)
    center,scale=framing_context()
    mid=center@b.basis(yaw,elev).T
    mid[:2]+=pan
    return yaw,elev,mid,scale,pan


@functools.lru_cache(maxsize=old.COUNT)
def input_image(i):
    with Image.open(old.DATA/'observations'/f'rgb_{i:03d}.png') as im:
        return im.convert('RGB').resize((SIDE_W,SIDE_H),Image.Resampling.LANCZOS)


def compose(i,t=None,phase='stream',show_gate=False):
    u=0 if t is None else float(t)
    eye,rotation=prior.interior_camera(u)
    yaw,elev,mid,scale,pan=framing(u)
    whole,glob=old.ortho(i,MAIN[2:],yaw,elev,(mid,scale))
    # The supporting view is freshly rendered as well, not an input photograph.
    inside,local=v.perspective(i,(SIDE_W,SIDE_H),eye,rotation,old.HFOV,ss=2)
    im=Image.new('RGB',SIZE,'white')
    im.paste(whole,MAIN[:2]);draw=ImageDraw.Draw(im)
    # Same display frustum as the supporting perspective view.
    glyph,_=b.project(old.camera_glyph(eye,rotation),MAIN[2:],yaw,elev,mid,scale)
    glyph+=np.array(MAIN[:2])
    for a,z in [(0,1),(0,2),(0,3),(0,4),(1,2),(2,3),(3,4),(4,1)]:
        draw.line([tuple(glyph[a]),tuple(glyph[z])],fill=BLUE,width=2)
    draw.text((40,28),'Nav3R',font=old.font(44,True),fill=INK)
    draw.text((224,42),'Streaming 3D reconstruction',font=old.font(28),fill=MUTED)
    draw.text((1880,44),'HM3D simulation / RGB-D',font=old.font(23),fill=MUTED,anchor='ra')
    draw.line((40,99,1880,99),fill=RULE,width=1)
    draw.text((40,121),'Accumulated point cloud',font=old.font(27,True),fill=INK)
    stage='3D inspection' if phase in ['inspect','preview'] else 'Sequential observations'
    draw.text((1410,125),stage,font=old.font(23),fill=BLUE,anchor='ra')
    draw.line((1454,122,1454,955),fill=RULE,width=1)
    draw.text((SIDE_X,160),'Current RGB input',font=old.font(25,True),fill=INK)
    im.paste(input_image(i),(SIDE_X,202))
    draw.rectangle((SIDE_X,202,SIDE_X+SIDE_W,202+SIDE_H),outline=RULE,width=1)
    draw.text((SIDE_X,438),f'Observation {i+1:02d} / {old.COUNT}',font=old.font(23),fill=MUTED)
    if show_gate and not v.M['rows'][i]['accepted']:
        draw.text((SIDE_X,474),'Update rejected; map retained',font=old.font(21),fill=ORANGE)
    draw.text((SIDE_X,536),'Reconstructed interior',font=old.font(25,True),fill=INK)
    im.paste(inside,(SIDE_X,578))
    draw.rectangle((SIDE_X,578,SIDE_X+SIDE_W,578+SIDE_H),outline=RULE,width=1)
    draw.line((SIDE_X,831,SIDE_X+24,831),fill=BLUE,width=3)
    draw.text((SIDE_X+34,818),'Marked display camera',font=old.font(22),fill=MUTED)
    draw.text((SIDE_X,866),'Same point cloud, another view',font=old.font(22),fill=MUTED)
    # Input count is an observation index, never an invented wall-clock/FPS claim.
    draw.text((40,964),'Uncompressed predicted geometry',font=old.font(23),fill=MUTED)
    for k in range(old.COUNT):
        step=1840/old.COUNT;xx=40+k*step
        draw.rounded_rectangle((xx,1001,xx+step-6,1005),radius=2,fill=BLUE if k<=i else '#E3E9ED')
    draw.text((40,1034),'Known intrinsics; predicted depths preserved; no completion',font=old.font(21),fill=MUTED)
    draw.text((1880,1034),'Simulator camera sweep / edited playback',font=old.font(21),fill=MUTED,anchor='ra')
    return im,dict(local=local,global_view=dict(glob,display_pan_projected_m=pan.tolist(),fixed_world_scale=True),display_camera_drawn=True)


def preview():
    protect();v.load();work=ROOT/'preview';work.mkdir(exist_ok=True)
    frames=[(0,None,'stream'),(4,None,'stream'),(6,None,'stream'),(44,None,'preview'),(44,.32,'inspect'),(44,.64,'inspect')]
    records=[];contact=Image.new('RGB',(1920,1620),'white')
    for j,(i,t,phase) in enumerate(frames):
        start=time.perf_counter();im,rec=compose(i,t,phase,True)
        im.save(work/f'frame_{j:02d}.png')
        small=im.resize((960,540),Image.Resampling.LANCZOS)
        contact.paste(small,((j%2)*960,(j//2)*540))
        records.append(dict(input=i+1,t=t,**rec))
        assert rec['global_view']['input_points']==rec['global_view']['projected_in_view']
        print('PREVIEW',j,'seconds',round(time.perf_counter()-start,2),flush=True)
    contact.save(work/'contact.jpg',quality=94)
    (work/'manifest.json').write_text(json.dumps(records,indent=2),encoding='utf8')


def animate():
    protect();v.load();out=ROOT/'deliverables';out.mkdir(exist_ok=True)
    plan=prior.animation_plan();ff=prior.ffmpeg();video=out/f'{NAME}.mp4'
    log=(ROOT/'encode.log').open('wb')
    proc=subprocess.Popen([ff,'-y','-f','rawvideo','-vcodec','rawvideo','-s','1920x1080','-pix_fmt','rgb24','-r','30','-i','-',
        '-an','-c:v','libx264','-crf','16','-preset','fast','-pix_fmt','yuv420p','-movflags','+faststart',str(video)],stdin=subprocess.PIPE,stderr=log)
    records=[];timeline=[];cache={};start=time.perf_counter()
    try:
        for n,(i,t,phase,alpha) in enumerate(plan):
            gate=phase=='stream';key=(i,t,phase,gate)
            if key not in cache:
                im,rec=compose(i,t,phase,gate)
                if len(cache)>old.COUNT+3:cache.clear()
                cache[key]=im;records.append(dict(frame=n,**rec))
                assert rec['global_view']['input_points']==rec['global_view']['projected_in_view']
            im=cache[key]
            if phase in ['fade-in','fade-out','replay']:
                blank=Image.new('RGB',SIZE,'white');draw=ImageDraw.Draw(blank)
                draw.text((40,28),'Nav3R',font=old.font(44,True),fill=INK)
                draw.text((960,530),f'Replay: {old.COUNT} RGB-D observations',font=old.font(31),fill=MUTED,anchor='mm')
                im=Image.blend(blank,im,alpha)
            proc.stdin.write(im.tobytes())
            if n==0:im.save(out/'nav3r_motion_poster.png')
            timeline.append(dict(frame=n,source_view=i+1,point_observations=v.ENDS[i],phase=phase,display_motion_t=t,alpha=alpha))
            if n%15==0:print('FRAME',n,'/',len(plan),'elapsed',round(time.perf_counter()-start,1),flush=True)
    finally:proc.stdin.close()
    code=proc.wait();log.close();assert code==0
    manifest=dict(frames=len(plan),fps=30,duration_seconds=len(plan)/30,resolution=list(SIZE),source_observations=old.COUNT,
        layout=dict(main_panel=list(MAIN),side_width=SIDE_W,main_width_fraction=MAIN[2]/(MAIN[2]+SIDE_W),native_rerender=True),
        source_version=str(prior.V09),point_observations=v.ENDS[-1],geometry_changed_relative_to_v09=False,
        predicted_depth_preserved=True,known_intrinsics_export=True,navigation_compression=False,geometry_completion=False,
        motion={**prior.motion_metrics(),'overview_fixed_scale_px_per_m':framing_context()[1]},
        overview_new_scale_px_per_m=framing_context()[1],plan=timeline,renders=records)
    (ROOT/'animation_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    print('MP4_COMPLETE',flush=True)
    gif()


def gif():
    ff=prior.ffmpeg();out=ROOT/'deliverables';video=out/f'{NAME}.mp4';palette=ROOT/'palette.png'
    filt='fps=15,scale=1280:-1:flags=lanczos'
    subprocess.run([ff,'-y','-i',str(video),'-vf',filt+',palettegen=max_colors=256:stats_mode=full','-frames:v','1',str(palette)],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    subprocess.run([ff,'-y','-i',str(video),'-i',str(palette),'-lavfi',filt+'[v];[v][1:v]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle','-loop','0',str(out/f'{NAME}.gif')],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    print('GIF_COMPLETE',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['preview','animate','gif']);a=ap.parse_args()
    {'preview':preview,'animate':animate,'gif':gif}[a.action]()
