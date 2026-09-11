"""Nav3R teaser: immutable genuine render insets, native vector method narrative."""
from pathlib import Path
import argparse, hashlib, json, os, shutil, subprocess, sys
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image, ImageDraw
from pypdf import PdfReader, PdfWriter

ROOT=Path(os.environ.get('NAV3R_V11_OUTPUT',str(Path(__file__).resolve().parent)))
SOURCE=Path(os.environ.get('NAV3R_V11_ASSET_SOURCE_ROOT',str(Path(__file__).resolve().parent.parent)))
V09=SOURCE/'scene_reselect_v09'; V10=SOURCE/'scene_motion_v10'
sys.path.insert(0,str(V09));import build_v09 as old
base=old.base; Figure=old.Figure
NAME='nav3r_livingroom_teaser'; STAGES=[0,6,44]
INK='#253744'; MUTED='#627581'; RULE='#CED8DF'
EDGES=['#B27643','#287F75','#286D9A']; FILLS=['#F0BC8A','#A8D5C8','#A7C8E1']
IDS=[0,1,3,6,37,44]
NS='http://www.w3.org/2000/svg'


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def snapshot():
    files=[]
    for root in [V09/'deliverables',V10/'deliverables',V09/'calibrated_data/dense',old.DATA/'dense',old.DATA/'observations']:
        files += [p for p in root.iterdir() if p.is_file()]
    files += [old.DATA/'manifest.json',old.DATA/'camera_poses.npz',SOURCE.parents[2]/'nav3r/stream_session.py']
    return {str(p):sha(p) for p in sorted(files)}


def reference_record():
    p=Path('D:/Wechat/xwechat_files/wxid_896gejvph5dr12_6ff9/temp/RWTemp/2026-09/63864075cd4d9af5a07e151512eb7664.png')
    return dict(path=str(p),sha256=sha(p),role='User-approved layout reference only; no source pixels reused')


def retained_ids(i):
    accepted=[r['index']+1 for r in old.v.M['rows'][:i+1] if r['accepted']]
    return accepted[:1]+accepted[max(1,len(accepted)-5):]


def fix_exports(work):
    path=work/f'{NAME}.svg';ET.register_namespace('',NS)
    tree=ET.parse(path);root=tree.getroot()
    root.find('{'+NS+'}title').text='Nav3R: streaming RGB-D reconstruction with bounded feature memory'
    root.find('{'+NS+'}desc').text='Nav3R teaser. Six genuine RGB observations; three whole-cloud renders at a shared world scale. Native vector text, arrows and cache schematic. Same v09 known-intrinsics re-export of predicted depths, not original estimated-intrinsics output. No navigation compression or geometric completion. Qualitative HM3D sweep, not a policy rollout or benchmark. Cache IDs are a schematic derived from accepted observation order and the anchor-plus-five-recent rule.'
    defs=root.find('{'+NS+'}defs')
    for n,color in enumerate([*EDGES,MUTED]):
        marker=ET.SubElement(defs,'{'+NS+'}marker',dict(id=f'arrow-{n}',markerWidth='6.4',markerHeight='4.8',refX='6.1',refY='2.4',markerUnits='userSpaceOnUse',orient='auto'))
        ET.SubElement(marker,'{'+NS+'}path',{'d':'M0 0L6.4 2.4L0 4.8Z','fill':color})
        for el in root.iter():
            if el.get('marker-end') and el.get('stroke')==color:el.set('marker-end',f'url(#arrow-{n})')
    tree.write(path,encoding='unicode')
    pdf=work/f'{NAME}.pdf';writer=PdfWriter();writer.clone_document_from_reader(PdfReader(pdf))
    writer.add_metadata({'/Title':'Nav3R - streaming RGB-D reconstruction','/Subject':'Shared-scale external point-cloud stages; bounded feature-cache schematic. Known-intrinsics re-export with predicted depths preserved. Uncompressed qualitative HM3D sweep; no completion; not a policy rollout or new benchmark.'})
    with pdf.open('wb') as f:writer.write(f)
    for suffix,width in [('',1520),('_column',480),('_print',2100)]:
        subprocess.run([old.b.POPPLER,'-png','-singlefile','-scale-to-x',str(width),'-scale-to-y','-1',str(pdf),str(work/f'{NAME}{suffix}')],check=True)
    audit=SOURCE.parents[2]/'.agents/skills/ts-figure-svg/scripts/audit_svg.py'
    cp=subprocess.run([sys.executable,'-X','utf8',str(audit),str(path),'--json',str(work/'skill_audit.json')],capture_output=True,text=True,encoding='utf8')
    (work/'skill_audit.stdout.txt').write_text(cp.stdout+cp.stderr,encoding='utf8')


def static(n=1):
    work=ROOT/f'round_{n:02d}';assets=work/'assets';assets.mkdir(parents=True,exist_ok=True)
    if not (ROOT/'source_before.json').exists():
        (ROOT/'source_before.json').write_text(json.dumps(snapshot(),indent=2),encoding='utf8')
    (ROOT/'reference.json').write_text(json.dumps(reference_record(),indent=2),encoding='utf8')
    shutil.copy2(Path(__file__),work/'build_snapshot.py')
    old.v.load();base.W=1520;base.H=840
    s=Figure(False)
    s.text(20,37,'Nav3R',size=36,bold=True,color=INK,id='brand')
    s.text(1500,37,'Streaming RGB-D reconstruction',size=28,anchor='end',color=INK,id='subtitle')
    s.text(20,80,'Selected RGB-D observations',size=27,bold=True,color=INK,id='input-heading')
    s.text(760,82,'Anchor reuse (schematic)',size=25,anchor='middle',color=MUTED,id='history-label')
    # History lookup arcs follow the supplied reference idiom. They connect
    # selected inputs, not measurements of attention weights.
    xs=[32+j*248 for j in range(6)]; iw=228; ih=128.25;fy=143
    # At input 45, input 7 has already left the sliding window. Both shown
    # lookups therefore point to the retained anchor (view 1), never to view 7.
    for a,b,yy,offset,color in [(0,3,102,10,EDGES[1]),(0,5,84,-10,EDGES[2])]:
        end=xs[a]+iw/2+offset
        s.path([('M',xs[b]+iw/2,130),('C',xs[b]+iw/2,yy,end,yy,end,130)],color=color,sw=1.8,arrow=True,id=f'anchor-lookup-view-{IDS[b]+1}')
    s.rect(20,132,1480,151,INK,None,r=2,id='filmstrip')
    for k in range(48):
        x=29+k*30.5
        for y in [136,275]:s.rect(x,y,12,4,'#F2F5F7',None,id=f'perforation-{k}-{y}')
    for j,(i,x) in enumerate(zip(IDS,xs)):
        c=0 if i==0 else 1 if i<=6 else 2
        s.image(old.DATA/'observations'/f'rgb_{i:03d}.png',x,fy,iw,ih,f'input-view-{i+1}')
        s.rect(x,fy,iw,ih,None,EDGES[c],sw=2.6,id=f'input-border-{i+1}')
        s.text(x+iw/2,312,f'View {i+1}',size=25,color=EDGES[c],anchor='middle',id=f'input-label-{i+1}')
        if j and i>IDS[j-1]+1:
            for k in range(3):s.circle(x-16+k*5,207,1.3,'#F2F5F7',None,id=f'skipped-inputs-{j}-{k}')
    regions=[(20,356,460,264),(520,356,460,264),(1020,356,480,264)]
    yaw,elev=(18,16)
    scale=min(old.d.fitting(i,(w,h),yaw,elev,pad=10)[1] for i,(_,_,w,h) in zip(STAGES,regions))
    records=[]
    for j,(i,(x,y,w,h)) in enumerate(zip(STAGES,regions)):
        mid,_=old.d.fitting(i,(w,h),yaw,elev,scale=scale)
        im,rec=old.ortho(i,(w*3,h*3),yaw,elev,(mid,scale*3))
        path=assets/f'geometry_{i+1}.png';im.save(path)
        s.image(path,x,y,w,h,f'geometry-stage-{i+1}')
        records.append(dict(kind='whole_cloud',**rec))
        cx=x+w/2
        s.text(cx,653,f'After {i+1} observation'+('' if i==0 else 's'),size=27,bold=True,anchor='middle',color=EDGES[j],id=f'stage-label-{i+1}')
        if j<2:s.line([(x+w+2,495),(x+w+32,495)],color=EDGES[j+1],sw=2.2,arrow=True,id=f'geometry-growth-{j}')
        # Fixed-size slot outline makes the bounded cache visible, rather than
        # copying the ever-growing cache in the source illustration.
        cache=retained_ids(i);bw=46;gap=9;left=cx-160.5;top=677
        s.rect(left-9,top-8,339,62,None,EDGES[j],r=5,sw=1.5,dash=True,id=f'cache-container-{i+1}')
        for k in range(6):
            present=k<len(cache);fill=FILLS[0] if k==0 else FILLS[j]
            xx=left+k*(bw+gap)
            s.rect(xx,top,bw,46,fill if present else '#EEF2F5',None,id=f'cache-slot-{i+1}-{k}')
            if present:s.text(xx+bw/2,top+31,str(cache[k]),size=25,anchor='middle',color=INK,id=f'cache-view-id-{i+1}-{cache[k]}')
        s.text(cx,758,'Retained feature cache',size=25,anchor='middle',color=INK,id=f'cache-label-{i+1}')
        records.append(dict(kind='cache_schematic',after_input=i+1,retained_input_ids=cache,slots=6,meaning='one block denotes one view feature group, not a tensor or point count'))
    s.text(760,791,'Shared-scale geometry; bounded cache: first-frame anchor + up to five recent views',size=25,anchor='middle',color=MUTED,id='cache-rule')
    s.text(760,824,'Known intrinsics; predicted depth preserved. Uncompressed; no geometric completion.',size=25,anchor='middle',color=MUTED,id='source-boundary')
    s.save(work,NAME);fix_exports(work)
    (work/'render_manifest.json').write_text(json.dumps(records,indent=2),encoding='utf8')
    print('STATIC_COMPLETE',n,flush=True)


def ffmpeg():
    sys.path.insert(0,'D:/Desktop/Nav3R/tools/teaser_runtime');import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def rebrand():
    out=ROOT/'deliverables';out.mkdir(parents=True,exist_ok=True);ff=ffmpeg()
    source=V10/'deliverables/cc_stream3r_livingroom_motion_v10.mp4'
    video=out/'nav3r_livingroom_motion.mp4'
    # Replace only the graphic title band. All cloud panels, timing, trajectory
    # and source imagery come from the completed v10 video, with no new rendering.
    filt="drawbox=x=0:y=0:w=1100:h=104:color=white:t=fill,drawtext=fontfile='C\\:/Windows/Fonts/arialbd.ttf':text='Nav3R':fontsize=40:fontcolor=0x253744:x=40:y=28,drawtext=fontfile='C\\:/Windows/Fonts/arial.ttf':text='Streaming indoor reconstruction':fontsize=28:fontcolor=0x627581:x=224:y=41"
    with (ROOT/'rebrand.log').open('wb') as log:
        subprocess.run([ff,'-y','-i',str(source),'-vf',filt,'-an','-c:v','libx264','-crf','16','-preset','fast','-pix_fmt','yuv420p','-movflags','+faststart','-metadata','title=Nav3R - streaming indoor reconstruction',str(video)],check=True,stderr=log,stdout=subprocess.DEVNULL)
    palette=ROOT/'palette.png';gf='fps=15,scale=1280:-1:flags=lanczos'
    subprocess.run([ff,'-y','-i',str(video),'-vf',gf+',palettegen=max_colors=256:stats_mode=full','-frames:v','1',str(palette)],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    subprocess.run([ff,'-y','-i',str(video),'-i',str(palette),'-lavfi',gf+'[v];[v][1:v]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle','-loop','0',str(video.with_suffix('.gif'))],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    (ROOT/'rebrand_manifest.json').write_text(json.dumps(dict(source=str(source),source_sha256=sha(source),brand='Nav3R',overlay_rectangle=[0,0,1100,104],frames=769,fps=30,duration_seconds=769/30,resolution=[1920,1080],geometry_and_timeline_changes=False,original_motion_manifest=str(V10/'animation_manifest.json'),video_reencoded=True),indent=2),encoding='utf8')
    for name,index in [('motion_poster',0),('motion_turn',552)]:
        subprocess.run([ff,'-v','error','-i',str(video),'-vf',f'select=eq(n\\,{index})','-frames:v','1',str(out/f'{name}.png')],check=True)
    print('REBRAND_COMPLETE',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['static','rebrand']);ap.add_argument('--round',type=int,default=1);args=ap.parse_args()
    static(args.round) if args.action=='static' else rebrand()
