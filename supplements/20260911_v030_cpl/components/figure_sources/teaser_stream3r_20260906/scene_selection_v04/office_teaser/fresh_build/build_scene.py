"""Scene-selected ZPlusM teaser; real predictions, no point decimation or completion."""
from pathlib import Path
import argparse,functools,importlib.util,json,math,os,subprocess,sys
import numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parent
PARENT=Path(os.environ.get('NAV3R_TEASER_SOURCE_ROOT',str(ROOT.parents[1])))
DATA=Path(os.environ.get('NAV3R_OFFICE_DATA',str(ROOT.parent/'data/candidates/cvZr5TUy5C5_scan2')))
spec=importlib.util.spec_from_file_location('dense_renderer',PARENT/'dense_v03/build_dense.py')
d=importlib.util.module_from_spec(spec);spec.loader.exec_module(d);b=d.b
M=json.loads((DATA/'manifest.json').read_text());N=len(M['rows']);STAGES=[0,N//4,N-1]
assert M['weights_sha256']=='68d306536b2652ce9f4a0f70ab59ad8aa221cd989a144147dfe1a33eecfcade1'
assert M['display_voxel_downsample'] is False and M['display_point_count_cap'] is None
HULL=Path(os.environ.get('NAV3R_OFFICE_HULL',str(ROOT/'framing_hulls.npz')))
with np.load(HULL) as h:d.HULLS={int(k.split('_')[-1]):h[k] for k in h.files}
d.MANIFEST=M;d.DENSE=DATA;d.POINTS=None;d.RGB=None;d.ENDS=None;d.ROOT=ROOT
b.ROOT=ROOT;b.OUT=ROOT/'deliverables';b.DATA=DATA;b.ROWS=M['rows'];b.POSES=np.load(DATA/'camera_poses.npz')['poses'];b.old.POSES=b.POSES
INK=b.INK;MUTED=b.MUTED;COL=b.ACCENTS;NAME='zplusm_office_teaser';YAW=45;ELEV=20

def support(i):return np.concatenate([d.HULLS[i],b.old.frustum(0),b.old.frustum(i)])
def fitting(i,size,yaw,elev,scale=None,pad=10):
 q=support(i)@b.basis(yaw,elev).T;lo=q.min(0);hi=q.max(0)
 if scale is None:scale=min((size[0]-2*pad)/(hi[0]-lo[0]),(size[1]-2*pad)/(hi[1]-lo[1]))
 return (lo+hi)/2,scale

def static(round_no,yaw,elev):
 work=ROOT/f'round_{round_no:02d}';work.mkdir(parents=True,exist_ok=True);assets=work/'assets';assets.mkdir(exist_ok=True)
 b.base.W=1520;b.base.H=746;s=d.ORIGINAL_FIGURE(False)
 s.text(20,26,'RGB-D observations',size=25,bold=True,color=INK,id='input-stream')
 s.text(1500,26,'ZPlusM dense reconstruction  |  HM3D office',size=25,anchor='end',color=MUTED,id='identity')
 ids=sorted(set([0,max(1,N//10),N//4,N//2,3*N//4,N-1]));assert len(ids)==6
 xs=[24+j*248 for j in range(6)];s.rect(18,40,1484,153,'#22323E',None,r=3,id='filmstrip')
 for j,i in enumerate(ids):
  x=xs[j];col=COL[0 if i==0 else 1 if i<=STAGES[1] else 2]
  s.image(DATA/'observations'/f'rgb_{i:03d}.png',x,50,232,130.5,f'observation-{i+1}')
  s.rect(x,181,232,3,col,None,id=f'view-time-{i+1}')
  for k in range(7):
   s.rect(x+10+k*32,43,16,3,'#E7ECEF',None,id=f'film-top-{j}-{k}');s.rect(x+10+k*32,188,16,3,'#E7ECEF',None,id=f'film-bottom-{j}-{k}')
  s.text(x+116,220,f'View {i+1}',size=25,anchor='middle',color=col,id=f'view-label-{i+1}')
 regions=[(10,224,302,380),(320,224,448,380),(776,224,734,380)]
 scale=min(fitting(i,(w,h),yaw,elev,pad=8)[1] for i,(x,y,w,h) in zip(STAGES,regions));records=[]
 for k,(i,(x,y,w,h)) in enumerate(zip(STAGES,regions)):
  mid,_=fitting(i,(w,h),yaw,elev,scale=scale)
  im,rec=d.render(i,(w*3,h*3),yaw,elev,(mid,scale*3),ss=2)
  path=assets/f'cloud_{i+1}.png';im.save(path);s.image(path,x,y,w,h,f'cloud-stage-{i+1}')
  for j in sorted(set([0,i])):
   q,_=b.project(b.old.frustum(j),(w,h),yaw,elev,mid,scale);q+=[x,y]
   for a,c in [(0,1),(0,2),(0,3),(0,4),(1,2),(2,3),(3,4),(4,1)]:s.line([tuple(q[a]),tuple(q[c])],color=COL[k],sw=1.8,id=f'camera-{k}-{j}-{a}-{c}')
  cx=x+w/2;start=xs[ids.index(i)]+116
  s.path([('M',start,227),('C',start,245,cx,238,cx,256)],color=COL[k],sw=2,arrow=True,id=f'input-output-{k}')
  s.text(cx,631,f'After view {i+1}',size=26,bold=True,color=COL[k],anchor='middle',id=f'stage-label-{k}')
  tx=cx-77;count=min(6,sum(r['accepted'] for r in M['rows'][:i+1]))
  for j in range(6):s.rect(tx+j*27,647,20,16,(COL[0] if j==0 else COL[k]) if j<count else '#E7EDF0',None,r=2,id=f'cache-{k}-{j}')
  s.rect(tx-7,641,169,29,None,b.RULE,r=5,sw=1,id=f'cache-boundary-{k}');records.append(rec)
 s.text(20,699,'Bounded feature cache: anchor + recent views',size=24,color=INK,id='memory')
 s.text(1500,699,'Dense outputs, before navigation compression',size=24,anchor='end',color=MUTED,id='provenance')
 s.text(760,726,'Shared 3D scale  |  RGB-D calibration  |  Simulator camera sweep',size=24,anchor='middle',color=MUTED,id='metric-boundary')
 s.save(work,NAME)
 import xml.etree.ElementTree as ET
 ns='http://www.w3.org/2000/svg';ET.register_namespace('',ns);svg=work/(NAME+'.svg');tree=ET.parse(svg);root=tree.getroot()
 root.find('{'+ns+'}title').text='ZPlusM: dense reconstruction of an HM3D office'
 root.find('{'+ns+'}desc').text='Original accepted metric-calibrated model predictions, before navigation voxelization and count cap. Qualitative camera sweep at existing camera positions in an ObjectNav scene, not a policy rollout or a full-scene completeness claim. Vector text, cameras and temporal structure with real image insets.'
 defs=root.find('{'+ns+'}defs')
 for j,col in enumerate(COL):
  marker=ET.SubElement(defs,'{'+ns+'}marker',dict(id=f'time-arrow-{j}',markerWidth='6.4',markerHeight='4.8',refX='6.1',refY='2.4',markerUnits='userSpaceOnUse',orient='auto'))
  ET.SubElement(marker,'{'+ns+'}path',{'d':'M0 0L6.4 2.4L0 4.8Z','fill':col})
  for el in root.iter():
   if el.get('marker-end') and el.get('stroke')==col:el.set('marker-end',f'url(#time-arrow-{j})')
 tree.write(svg,encoding='unicode')
 from pypdf import PdfReader,PdfWriter
 pdf=work/(NAME+'.pdf');writer=PdfWriter();writer.clone_document_from_reader(PdfReader(pdf))
 writer.add_metadata({'/Title':'ZPlusM dense office reconstruction','/Subject':'Original predictions before navigation compression; selected qualitative RGB-D simulator sweep; hybrid vector figure'})
 with pdf.open('wb') as f:writer.write(f)
 for suffix,width in [('',1520),('_column',480),('_print',2100)]:
  subprocess.run([b.POPPLER,'-png','-singlefile','-scale-to-x',str(width),'-scale-to-y','-1',str(pdf),str(work/(NAME+suffix))],check=True)
 (work/'render_manifest.json').write_text(json.dumps(records,indent=2))
 audit=subprocess.run([sys.executable,'-X','utf8',str(PARENT.parents[2]/'.agents/skills/ts-figure-svg/scripts/audit_svg.py'),str(svg),'--json',str(work/'skill_audit.json')],capture_output=True,text=True,encoding='utf8')
 (work/'skill_audit.stdout.txt').write_text(audit.stdout+audit.stderr)
 print('STATIC',work,flush=True)

@functools.lru_cache(maxsize=1)
def movie_framing():
 p=support(N-1);center=(p.min(0)+p.max(0))/2
 projections=[(p-center)@b.basis(a,e).T for a in np.linspace(YAW-12,YAW+12,49) for e in [ELEV,ELEV+6]]
 lo=np.min([q.min(0) for q in projections],axis=0);hi=np.max([q.max(0) for q in projections],axis=0)
 return center,min(1720/(hi[0]-lo[0]),660/(hi[1]-lo[1])),(lo[:2]+hi[:2])/2
def compose(i,yaw,elev,show_gate=False):
 center,scale,offset=movie_framing();mid=center@b.basis(yaw,elev).T;mid[:2]+=offset
 scene,rec=d.render(i,(1820,710),yaw,elev,(mid,scale),ss=2,cameras=True)
 im=Image.new('RGB',(1920,1080),'white');im.paste(scene,(50,90));draw=ImageDraw.Draw(im)
 draw.text((45,30),'ZPlusM',font=b.movie_font(37,True),fill=INK);draw.text((240,39),'Dense reconstruction',font=b.movie_font(26),fill=MUTED)
 draw.text((1875,36),'HM3D office',font=b.movie_font(24),fill=MUTED,anchor='ra')
 x,y,w,h=45,824,288,162
 rgb=Image.open(DATA/'observations'/f'rgb_{i:03d}.png').convert('RGB').resize((w,h),Image.Resampling.LANCZOS);im.paste(rgb,(x,y))
 draw.rectangle((x,y,x+w,y+h),outline='#CBD5DB',width=1)
 draw.text((x,y-29),'RGB-D input',font=b.movie_font(22),fill=INK)
 draw.text((x+w-5,y+8),f'{i+1:02d} / {N:02d}',font=b.movie_font(20,True),fill='white',anchor='ra',stroke_width=1,stroke_fill=INK)
 draw.text((1875,961),'Before navigation compression',font=b.movie_font(25),fill=INK,anchor='ra')
 if show_gate and not M['rows'][i]['accepted']:draw.text((365,957),'Geometry retained',font=b.movie_font(22),fill=COL[0])
 for k in range(N):
  step=1830/N;xx=45+k*step;draw.rounded_rectangle((xx,1007,xx+step-6,1011),radius=2,fill=COL[2] if k<=i else '#E4EAED')
 draw.text((45,1035),'RGB-D-calibrated predictions; simulator poses',font=b.movie_font(20),fill=MUTED)
 draw.text((1875,1035),'Qualitative camera sweep / edited playback',font=b.movie_font(20),fill=MUTED,anchor='ra')
 return im,rec
def animate():
 b.OUT.mkdir(exist_ok=True);fps=30;plan=[(N-1,YAW,ELEV,'preview',1)]*36
 for k in range(12):plan.append((N-1,YAW,ELEV,'fade-out',1-(k+1)/12))
 plan.extend([(0,YAW,ELEV,'replay',0)]*9)
 for k in range(12):plan.append((0,YAW,ELEV,'fade-in',(k+1)/12))
 plan.extend([(0,YAW,ELEV,'stream',1)]*24)
 hold=max(6,round(390/(N-1)))
 for i in range(1,N):plan.extend([(i,YAW,ELEV,'stream',1)]*hold)
 plan.extend([(N-1,YAW,ELEV,'orbit',1)]*15)
 for k in range(120):
  t=(k+1)/120;plan.append((N-1,YAW+12*math.sin(2*math.pi*t)*math.sin(math.pi*t)**2,ELEV+6*math.sin(math.pi*t)**2,'orbit',1))
 plan.extend([(N-1,YAW,ELEV,'preview',1)]*18)
 sys.path.insert(0,'D:/Desktop/Nav3R/tools/teaser_runtime');import imageio_ffmpeg
 ff=imageio_ffmpeg.get_ffmpeg_exe();video=b.OUT/(NAME+'.mp4');log=(ROOT/'encode.log').open('wb')
 proc=subprocess.Popen([ff,'-y','-f','rawvideo','-vcodec','rawvideo','-s','1920x1080','-pix_fmt','rgb24','-r','30','-i','-',
  '-an','-c:v','libx264','-crf','17','-preset','fast','-pix_fmt','yuv420p','-movflags','+faststart',str(video)],stdin=subprocess.PIPE,stderr=log)
 cache={};records=[];timeline=[];samples=[];sample_ids=np.linspace(0,len(plan)-1,12).astype(int)
 try:
  for n,(i,yaw,elev,phase,alpha) in enumerate(plan):
   show_gate=phase=='stream';key=(i,round(yaw,6),round(elev,6),show_gate)
   if key not in cache:
    im,rec=compose(i,yaw,elev,show_gate)
    if len(cache)>N+2:cache.clear()
    cache[key]=im;records.append(dict(frame=n,**rec))
   im=cache[key]
   if phase in ['fade-out','fade-in','replay']:
    blank=Image.new('RGB',(1920,1080),'white');draw=ImageDraw.Draw(blank);draw.text((45,30),'ZPlusM',font=b.movie_font(37,True),fill=INK)
    draw.text((960,540),f'Replay: {N} RGB-D observations',font=b.movie_font(32),fill=MUTED,anchor='mm');im=Image.blend(blank,im,alpha)
   proc.stdin.write(im.tobytes());timeline.append(dict(frame=n,source_view=i+1,dense_points=d.ENDS[i],phase=phase,yaw=yaw,elev=elev,alpha=alpha))
   if n in sample_ids:samples.append(im.resize((768,432),Image.Resampling.LANCZOS))
   if n%60==0:print('FRAME',n,'/',len(plan),flush=True)
 finally:proc.stdin.close()
 code=proc.wait();log.close();assert code==0
 palette=ROOT/'palette.png';filt='fps=15,scale=1280:-1:flags=lanczos'
 subprocess.run([ff,'-y','-i',str(video),'-vf',filt+',palettegen=max_colors=256:stats_mode=full','-frames:v','1',str(palette)],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
 subprocess.run([ff,'-y','-i',str(video),'-i',str(palette),'-lavfi',filt+'[v];[v][1:v]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle','-loop','0',str(b.OUT/(NAME+'.gif'))],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
 sheet=Image.new('RGB',(1536,432*math.ceil(len(samples)/2)),'white')
 for j,im in enumerate(samples):sheet.paste(im,((j%2)*768,(j//2)*432))
 sheet.save(ROOT/'motion_contact.png')
 (ROOT/'animation_manifest.json').write_text(json.dumps(dict(frames=len(plan),fps=30,resolution=[1920,1080],duration_seconds=len(plan)/30,
  source_observations=N,geometry_interpolation=False,point_decimation=False,plan=timeline,renders=records),indent=2))
 print('ANIMATION_COMPLETE',len(plan)/30,flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('action',choices=['static','poster','animate']);ap.add_argument('--round',type=int,default=1)
 ap.add_argument('--yaw',type=float,default=45);ap.add_argument('--elev',type=float,default=20);a=ap.parse_args();YAW=a.yaw;ELEV=a.elev
 if a.action=='static':static(a.round,a.yaw,a.elev)
 elif a.action=='poster':
  im,rec=compose(N-1,YAW,ELEV);im.save(ROOT/'poster.png');(ROOT/'poster_camera.json').write_text(json.dumps(rec,indent=2))
 else:animate()
