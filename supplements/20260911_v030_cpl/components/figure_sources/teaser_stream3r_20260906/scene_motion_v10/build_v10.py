"""Animation-only camera revision; read immutable v09 predictions and renderer.

No PDF/SVG, model output, point membership, color, or source file is changed.
Both panels share the same source cloud; only display cameras move.
"""
from pathlib import Path
import argparse, functools, hashlib, json, math, os, subprocess, sys, time
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
V09 = ROOT.parent / 'scene_reselect_v09'
sys.path.insert(0, str(V09))
import build_v09 as old

v, d, b = old.v, old.d, old.b
NAME = 'cc_stream3r_livingroom_motion_v10'
SIZE = (560, 484)
MOTION_FRAMES = 300
FPS = 30


def phase(t):
    """C2-continuous departure and return, not an abrupt looping camera."""
    u = t * t * t * (10 - 15 * t + 6 * t * t)
    return 2 * math.pi * u


def interior_camera(t):
    a = phase(t)
    side = .43 * math.sin(a) + .07 * math.sin(a) ** 2
    forward = .16 * (1 - math.cos(a))
    up = .07 * (1 - math.cos(a))
    eye = old.EYE + old.R[:, 0] * side - old.R[:, 2] * forward + old.R[:, 1] * up
    # A modest leftward look bias on the return arc keeps the scanned room's
    # right-hand boundary outside the interior frustum. This rotates the display
    # camera only; the overview continues to show the entire original point set.
    look_bias = 2.5 * max(0.0, -math.sin(a)) ** 2
    return eye, v.rotate(old.look_at(eye), look_bias, 0)


def overview_camera(t):
    a = phase(t)
    return (old.YAW + 32 * math.sin(a),
            old.ELEV + 6 * (1 - math.cos(a)),
            np.array([.40 * math.sin(a), .15 * (1 - math.cos(a))]))


@functools.lru_cache(maxsize=1)
def overview_framing_context():
    hull = d.HULLS[old.LAST]
    center = (hull.min(0) + hull.max(0)) / 2
    # Frame the exact cloud convex hull at all animation poses, without zooming
    # or changing cloud membership. The orthographic pan is in projected meters.
    available = np.array(SIZE) / 2 - 16
    scale = float('inf')
    for t in np.linspace(0, 1, 1201):
        yaw, elev, pan = overview_camera(t)
        q = (hull - center) @ b.basis(yaw, elev).T
        extent = np.max(np.abs(q[:, :2] - pan), axis=0)
        scale = min(scale, float(np.min(available / extent)))
    return center, scale


def overview_framing(t):
    yaw, elev, pan = overview_camera(t)
    center, scale = overview_framing_context()
    mid = center @ b.basis(yaw, elev).T
    mid[:2] += pan
    return yaw, elev, mid, scale, pan


@functools.lru_cache(maxsize=old.COUNT)
def static_overview(i):
    yaw, elev, mid, scale, _ = overview_framing(0)
    return old.ortho(i, SIZE, yaw, elev, (mid, scale))


def compose(i, t=None, show_gate=False):
    moving = t is not None
    t = 0.0 if t is None else float(t)
    eye, rotation = interior_camera(t)
    inside, local_rec = v.perspective(i, (1276, 718), eye, rotation, old.HFOV, ss=2)
    yaw, elev, mid, scale, pan = overview_framing(t)
    if moving:
        whole, global_rec = old.ortho(i, SIZE, yaw, elev, (mid, scale))
    else:
        whole, global_rec = static_overview(i)
    whole = whole.copy()
    draw = ImageDraw.Draw(whole)
    q, _ = b.project(old.camera_glyph(eye, rotation), SIZE, yaw, elev, mid, scale)
    for a, z in [(0,1), (0,2), (0,3), (0,4), (1,2), (2,3), (3,4), (4,1)]:
        draw.line([tuple(q[a]), tuple(q[z])], fill=old.COL[2], width=2)
    im = Image.new('RGB', (1920, 1080), 'white')
    im.paste(whole, (24, 188))
    im.paste(inside, (604, 172))
    draw = ImageDraw.Draw(im)
    draw.text((40,28), 'CC-STream3R', font=old.font(40,True), fill=old.INK)
    draw.text((390,41), 'Streaming indoor reconstruction', font=old.font(28), fill=old.MUTED)
    draw.text((1880,42), 'HM3D / RGB-D', font=old.font(24), fill=old.MUTED, anchor='ra')
    draw.text((40,130), 'Accumulating geometry', font=old.font(27,True), fill=old.INK)
    draw.text((604,130), 'Inside the reconstructed room', font=old.font(27,True), fill=old.INK)
    draw.rectangle((603,171,1880,890), outline=old.RULE, width=1)
    draw.line((58,677,86,677), fill=old.COL[2], width=3)
    draw.text((98,665), 'Interior display camera', font=old.font(21), fill=old.MUTED)
    x,y = 58,743
    with Image.open(old.DATA/'observations'/f'rgb_{i:03d}.png') as rgb:
        im.paste(rgb.convert('RGB').resize((384,216),Image.Resampling.LANCZOS),(x,y))
    draw.rectangle((x,y,x+384,y+216), outline=old.COL[0], width=2)
    draw.text((x,y-31), 'Current RGB-D input', font=old.font(23), fill=old.INK)
    draw.text((x+376,y+9), f'{i+1:02d} / {old.COUNT}', font=old.font(22,True), fill='white', anchor='ra', stroke_width=1, stroke_fill=old.INK)
    draw.text((1880,924), 'Known intrinsics; predicted depth preserved', font=old.font(25), fill=old.INK, anchor='ra')
    if show_gate and not v.M['rows'][i]['accepted']:
        draw.text((604,924), 'Geometry retained', font=old.font(23), fill=old.COL[0])
    for k in range(old.COUNT):
        step=1840/old.COUNT; xx=40+k*step
        draw.rounded_rectangle((xx,1001,xx+step-6,1005),radius=2,fill=old.COL[2] if k<=i else '#E3E9ED')
    draw.text((40,1034), 'Same predicted depths; calibrated camera rays', font=old.font(21), fill=old.MUTED)
    draw.text((1880,1034), 'Simulator camera sweep / edited playback', font=old.font(21), fill=old.MUTED, anchor='ra')
    global_rec = dict(global_rec, display_pan_projected_m=pan.tolist(), fixed_world_scale=True)
    return im, dict(local=local_rec, global_view=global_rec, display_camera_drawn=True)


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def snapshot():
    paths = list((V09/'deliverables').glob('*'))
    paths += list((v.CALIBRATED/'dense').glob('*.npz'))
    paths += list((old.DATA/'dense').glob('*.npz'))
    paths += [old.DATA/'manifest.json',old.DATA/'camera_poses.npz',V09/'build_v09.py',V09/'render_views.py']
    return {str(p.resolve()):sha(p) for p in sorted(paths) if p.is_file()}


def motion_metrics():
    ts=np.linspace(0,1,1201)
    cameras=[interior_camera(float(t)) for t in ts]
    eyes=np.array([c[0] for c in cameras])
    local_delta=(eyes-old.EYE)@old.R
    rotations=np.array([c[1] for c in cameras])
    pairs=rotations[::12].reshape(-1,9)@rotations[::12].reshape(-1,9).T
    max_rotation=float(np.degrees(np.arccos(np.clip((pairs.min()-1)/2,-1,1))))
    coverviews=[overview_camera(t) for t in ts]
    return dict(
        motion_seconds=MOTION_FRAMES/FPS,
        interior_side_span_m=float(np.ptp(local_delta[:,0])),
        interior_forward_span_m=float(np.ptp(local_delta[:,2])),
        interior_vertical_span_m=float(np.ptp(local_delta[:,1])),
        interior_max_rotation_span_deg=max_rotation,
        interior_max_displacement_from_base_m=float(np.linalg.norm(eyes-old.EYE,axis=1).max()),
        interior_travel_m=float(np.linalg.norm(np.diff(eyes,axis=0),axis=1).sum()),
        overview_yaw_span_deg=float(np.ptp([c[0] for c in coverviews])),
        overview_elevation_span_deg=float(np.ptp([c[1] for c in coverviews])),
        overview_horizontal_pan_span_m=float(np.ptp([c[2][0] for c in coverviews])),
        overview_vertical_pan_span_m=float(np.ptp([c[2][1] for c in coverviews])),
        overview_fixed_scale_px_per_m=float(overview_framing_context()[1]),
        equal_start_end_pose=bool(np.allclose(eyes[0],eyes[-1]) and np.allclose(rotations[0],rotations[-1])),
        endpoint_velocity_zero=True,
    )


def preview():
    work=ROOT/'preview_04';work.mkdir(parents=True,exist_ok=True)
    if not (ROOT/'source_before.json').exists():
        (ROOT/'source_before.json').write_text(json.dumps(snapshot(),indent=2),encoding='utf8')
    records=[];thumbs=[]
    for k,t in enumerate(np.linspace(0,1,13)):
        start=time.perf_counter()
        im,rec=compose(old.LAST,float(t))
        im.save(work/f'frame_{k:02d}.jpg',quality=94)
        thumb=im.resize((768,432),Image.Resampling.LANCZOS)
        draw=ImageDraw.Draw(thumb);draw.rectangle((0,0,150,25),fill='white')
        draw.text((6,3),f't = {t:.3f}',font=old.font(18),fill=old.INK)
        thumbs.append(thumb);records.append(dict(t=float(t),**rec))
        print('PREVIEW',k,round(time.perf_counter()-start,2),'s coverage',rec['local']['projected_surface_coverage'],flush=True)
    for start in [0,6,12]:
        subset=thumbs[start:start+6]
        contact=Image.new('RGB',(1536,math.ceil(len(subset)/2)*432),'white')
        for j,im in enumerate(subset):contact.paste(im,((j%2)*768,(j//2)*432))
        contact.save(work/f'contact_{start:02d}.jpg',quality=94)
    (work/'manifest.json').write_text(json.dumps(records,indent=2),encoding='utf8')
    metrics=motion_metrics()
    (ROOT/'motion_metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf8')
    print(json.dumps(metrics,indent=2),flush=True)


def animation_plan():
    plan=[(old.LAST,None,'preview',1)]*30
    plan += [(old.LAST,None,'fade-out',1-(k+1)/10) for k in range(10)]
    plan += [(0,None,'replay',0)]*8
    plan += [(0,None,'fade-in',(k+1)/10) for k in range(10)]
    plan += [(0,None,'stream',1)]*20
    for i in range(1,old.COUNT):plan += [(i,None,'stream',1)]*8
    plan += [(old.LAST,None,'inspect',1)]*15
    plan += [(old.LAST,(k+1)/MOTION_FRAMES,'inspect',1) for k in range(MOTION_FRAMES)]
    plan += [(old.LAST,None,'preview',1)]*24
    return plan


def ffmpeg():
    sys.path.insert(0,'D:/Desktop/Nav3R/tools/teaser_runtime')
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def animate():
    v.load();out=ROOT/'deliverables';out.mkdir(exist_ok=True)
    plan=animation_plan();ff=ffmpeg();video=out/f'{NAME}.mp4'
    log=(ROOT/'encode.log').open('wb')
    proc=subprocess.Popen([ff,'-y','-f','rawvideo','-vcodec','rawvideo','-s','1920x1080','-pix_fmt','rgb24','-r',str(FPS),'-i','-',
        '-an','-c:v','libx264','-crf','16','-preset','fast','-pix_fmt','yuv420p','-movflags','+faststart',str(video)],stdin=subprocess.PIPE,stderr=log)
    records=[];timeline=[];cache={};start=time.perf_counter()
    try:
        for n,(i,t,phase_name,alpha) in enumerate(plan):
            gate=phase_name=='stream';key=(i,t,gate)
            if key not in cache:
                im,rec=compose(i,t,gate)
                if len(cache)>old.COUNT+3:cache.clear()
                cache[key]=im;records.append(dict(frame=n,**rec))
            im=cache[key]
            if phase_name in ['fade-in','fade-out','replay']:
                blank=Image.new('RGB',(1920,1080),'white');draw=ImageDraw.Draw(blank)
                draw.text((40,28),'CC-STream3R',font=old.font(40,True),fill=old.INK)
                draw.text((960,530),f'Replay: {old.COUNT} RGB-D observations',font=old.font(31),fill=old.MUTED,anchor='mm')
                im=Image.blend(blank,im,alpha)
            proc.stdin.write(im.tobytes())
            timeline.append(dict(frame=n,source_view=i+1,point_observations=v.ENDS[i],phase=phase_name,display_motion_t=t,alpha=alpha))
            if n%15==0:print('FRAME',n,'/',len(plan),'elapsed',round(time.perf_counter()-start,1),flush=True)
    finally:proc.stdin.close()
    code=proc.wait();log.close();assert code==0
    filt='fps=15,scale=1280:-1:flags=lanczos';palette=ROOT/'palette.png'
    subprocess.run([ff,'-y','-i',str(video),'-vf',filt+',palettegen=max_colors=256:stats_mode=full','-frames:v','1',str(palette)],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    subprocess.run([ff,'-y','-i',str(video),'-i',str(palette),'-lavfi',filt+'[v];[v][1:v]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle','-loop','0',str(out/f'{NAME}.gif')],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    manifest=dict(frames=len(plan),fps=FPS,duration_seconds=len(plan)/FPS,resolution=[1920,1080],motion=motion_metrics(),
        source_version=str(V09),source_observations=old.COUNT,point_observations=v.ENDS[-1],
        geometry_changed_relative_to_v09=False,known_sensor_intrinsics_corrected=True,predicted_depth_preserved=True,
        source_decimated=False,source_colors_modified=False,geometry_interpolation=False,section_plane=None,
        explanation='Camera-only animation revision. Same v09 known-sensor-intrinsics re-export of predicted depths, not original estimated-intrinsics export or a new navigation experiment. Both final display cameras translate and rotate; overview scale remains constant. No source geometry edits, filtering, filling or input replacement.',
        plan=timeline,renders=records)
    (ROOT/'animation_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    print('ANIMATION_COMPLETE',len(plan)/FPS,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['preview','animate','metrics']);args=ap.parse_args()
    if args.action=='preview':preview()
    elif args.action=='animate':animate()
    else:print(json.dumps(motion_metrics(),indent=2))
