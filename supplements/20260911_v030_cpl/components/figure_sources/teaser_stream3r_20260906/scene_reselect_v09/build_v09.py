"""Scene-first indoor teaser: complete geometry context plus rendered interior."""
from pathlib import Path
import argparse,functools,importlib.util,json,math,os,subprocess,sys
import numpy as np
from PIL import Image,ImageDraw,ImageFont
sys.path.append(str(Path(os.environ.get('NAV3R_TEASER_SOURCE_ROOT',str(Path(__file__).resolve().parent.parent)))/'scene_view_v05'))
os.environ['NAV3R_RASTER_FAST']='1'
import render_views as v
ROOT=Path(os.environ.get('NAV3R_OUTPUT_ROOT',str(Path(__file__).resolve().parent)));SOURCE=v.SOURCE;DATA=v.DATA;NAME='cc_stream3r_livingroom_teaser'
COUNT=len(v.M['rows']);LAST=COUNT-1;STYLE=json.loads((v.ROOT/'style.json').read_text())
spec=importlib.util.spec_from_file_location('dense',SOURCE/'dense_v03/build_dense.py');d=importlib.util.module_from_spec(spec);spec.loader.exec_module(d)
b=d.b;base=b.base;Figure=d.ORIGINAL_FIGURE
d.cloud=lambda i:(v.POINTS[:v.ENDS[i]],v.COLORS[:v.ENDS[i]])
with np.load(v.ROOT/'framing_hulls.npz') as h:d.HULLS={int(k.split('_')[-1]):h[k] for k in h.files}
INK='#253744';MUTED='#627581';RULE='#D7E0E5';COL=['#AF713A','#247E73','#246A96'];STAGES=[0,6,LAST]
YAW=STYLE['whole_yaw'];ELEV=STYLE['whole_elevation']
ORIGINAL_EYE=v.POSES[0,:3,3].copy()
ORIGINAL_R=TARGET=EYE=R=HFOV=None

def look_at(eye):
 forward=TARGET-eye;forward/=np.linalg.norm(forward);right=np.cross(forward,ORIGINAL_R[:,1]);right/=np.linalg.norm(right)
 return np.stack([right,np.cross(right,forward),-forward],axis=1)

def configure(n=None):
 global ORIGINAL_R,TARGET,EYE,R,HFOV
 n=STYLE['final_round'] if n is None else n
 cfg=STYLE['rounds'][str(n)]
 ORIGINAL_R=v.rotate(v.POSES[0,:3,:3],cfg['yaw'],cfg['pitch'])
 TARGET=ORIGINAL_EYE-ORIGINAL_R[:,2]*cfg.get('target_distance',2.5)
 EYE=ORIGINAL_EYE+ORIGINAL_R[:,0]*cfg['right']+ORIGINAL_R[:,1]*cfg['up']-ORIGINAL_R[:,2]*cfg['forward']
 R=look_at(EYE);HFOV=cfg['hfov']
configure()

def font(size,bold=False):return ImageFont.truetype('C:/Windows/Fonts/'+('arialbd.ttf' if bold else 'arial.ttf'),size)

def ortho(i,size,yaw=None,elev=None,framing=None):
 yaw=YAW if yaw is None else yaw;elev=ELEV if elev is None else elev
 v.load();return d.render(i,size,yaw,elev,framing,ss=2)

def finish(s,work,records):
 s.save(work,NAME)
 import xml.etree.ElementTree as ET
 ns='http://www.w3.org/2000/svg';ET.register_namespace('',ns);path=work/f'{NAME}.svg';tree=ET.parse(path);root=tree.getroot()
 root.find('{'+ns+'}title').text='CC-STream3R: streaming indoor reconstruction'
 root.find('{'+ns+'}desc').text='Known-sensor-intrinsics correction of uncompressed model-predicted depths in HM3D. This differs from the original estimated-intrinsics export; model depths, point count, colors, confidence and acceptance are preserved. Not a rerun of the navigation benchmark. Complete point-cloud overviews share world scale. The larger interior panel is a perspective rendering of the same final cloud, not an input photograph. Real RGB observations appear only in the labelled input filmstrip. No section plane, geometry cleaning or completion. Vector annotation with genuine raster insets.'
 defs=root.find('{'+ns+'}defs')
 for j,col in enumerate(COL):
  marker=ET.SubElement(defs,'{'+ns+'}marker',dict(id=f'arrow-{j}',markerWidth='6.4',markerHeight='4.8',refX='6.1',refY='2.4',markerUnits='userSpaceOnUse',orient='auto'))
  ET.SubElement(marker,'{'+ns+'}path',{'d':'M0 0L6.4 2.4L0 4.8Z','fill':col})
  for el in root.iter():
   if el.get('marker-end') and el.get('stroke')==col:el.set('marker-end',f'url(#arrow-{j})')
 tree.write(path,encoding='unicode')
 from pypdf import PdfReader,PdfWriter
 pdf=work/f'{NAME}.pdf';writer=PdfWriter();writer.clone_document_from_reader(PdfReader(pdf));writer.add_metadata({'/Title':'CC-STream3R - streaming indoor reconstruction','/Subject':'Known-intrinsics export correction; model-predicted depths preserved. Qualitative HM3D simulator sweep, not policy rollout or new navigation result. Hybrid vector figure.'})
 with pdf.open('wb') as f:writer.write(f)
 for suffix,width in [('',1520),('_column',480),('_print',2100)]:
  subprocess.run([b.POPPLER,'-png','-singlefile','-scale-to-x',str(width),'-scale-to-y','-1',str(pdf),str(work/f'{NAME}{suffix}')],check=True)
 (work/'render_manifest.json').write_text(json.dumps(records,indent=2))
 audit=subprocess.run([sys.executable,'-X','utf8',str(SOURCE.parents[2]/'.agents/skills/ts-figure-svg/scripts/audit_svg.py'),str(path),'--json',str(work/'skill_audit.json')],capture_output=True,text=True,encoding='utf8')
 (work/'skill_audit.stdout.txt').write_text(audit.stdout+audit.stderr)

def static(n):
 configure(n)
 v.load();work=ROOT/f'round_{n:02d}';assets=work/'assets';assets.mkdir(parents=True,exist_ok=True);base.W=1520;base.H=858;s=Figure(False);records=[]
 s.text(20,33,'CC-STream3R',size=32,bold=True,color=INK,id='title')
 s.text(1500,33,'Streaming indoor reconstruction',size=28,anchor='end',color=INK,id='subtitle')
 s.text(20,74,'Selected RGB-D observations',size=25,bold=True,color=MUTED,id='inputs')
 ids=[0,1,3,15,18,30,33,37];xs=[24+j*186 for j in range(8)]
 s.rect(18,86,1484,110,'#253744',None,r=3,id='filmstrip')
 for j,i in enumerate(ids):
  x=xs[j];col=COL[0 if i==0 else 1 if i<=STAGES[1] else 2]
  s.image(DATA/'observations'/f'rgb_{i:03d}.png',x,91,174,97.875,f'observation-{i+1}')
  s.rect(x,190,174,3,col,None,id=f'time-mark-{i+1}')
  s.text(x+87,224,f'View {i+1}',size=25,anchor='middle',color=col,id=f'input-label-{i+1}')
 s.text(20,270,'(a) Accumulating geometry',size=27,bold=True,color=INK,id='geometry-title')
 s.text(636,270,'(b) Interior view at the marked camera',size=27,bold=True,color=INK,id='interior-title')
 regions=[(30,294,210,176),(245,286,365,188),(60,546,540,215)]
 scale=min(d.fitting(i,(w,h),YAW,ELEV,pad=7)[1] for i,(x,y,w,h) in zip(STAGES,regions))
 for k,(i,(x,y,w,h)) in enumerate(zip(STAGES,regions)):
  mid,_=d.fitting(i,(w,h),YAW,ELEV,scale=scale);im,rec=ortho(i,(w*3,h*3),framing=(mid,scale*3))
  path=assets/f'geometry_{i+1}.png';im.save(path);s.image(path,x,y,w,h,f'geometry-stage-{i+1}');records.append(dict(kind='full_geometry',**rec))
  if k==2:
   q,_=b.project(camera_glyph(EYE,R),(w,h),YAW,ELEV,mid,scale);q+=[x,y]
   for a,z in [(0,1),(0,2),(0,3),(0,4),(1,2),(2,3),(3,4),(4,1)]:s.line([tuple(q[a]),tuple(q[z])],color=COL[2],sw=2,id=f'display-camera-{a}-{z}')
   s.path([('M',*q[0]),('L',502,731),('L',511,731)],color=COL[2],sw=1.4,id='viewpoint-leader')
   s.text(620,739,'Viewpoint',size=25,anchor='end',color=COL[2],id='viewpoint-label')
  label_y=500 if k<2 else 788
  s.text(x+w/2,label_y,f'{i+1} view'+('' if i==0 else 's'),size=25,bold=True,anchor='middle',color=COL[k],id=f'geometry-label-{i+1}')
  if k==0:s.line([(218,495),(282,495)],color=COL[1],sw=2,arrow=True,id='growth-arrow-0')
  if k==1:s.path([('M',555,498),('C',610,520,525,530,425,544)],color=COL[2],sw=2,arrow=True,id='growth-arrow-1')
  tx=x+w/2-58
  for j in range(6):s.rect(tx+j*20,label_y+15,15,12,(COL[0] if j==0 else COL[k]) if j<min(6,sum(r['accepted'] for r in v.M['rows'][:i+1])) else '#E7EDF0',None,r=1.5,id=f'cache-{k}-{j}')
 s.text(330,846,'Shared scale; bounded feature cache',size=25,anchor='middle',color=MUTED,id='cache-note')
 interior,rec=v.perspective(LAST,(1728,972),EYE,R,HFOV,ss=2);path=assets/'interior_final.png';interior.save(path)
 s.image(path,636,286,864,486,'rendered-interior');s.rect(636,286,864,486,None,RULE,sw=1,id='interior-border');records.append(dict(kind='interior_perspective',**rec))
 s.text(1068,813,'Known intrinsics; predicted depth preserved',size=25,bold=True,anchor='middle',color=INK,id='dense-note')
 s.text(1068,846,'Uncompressed; no geometric completion',size=25,anchor='middle',color=MUTED,id='provenance')
 finish(s,work,records)

def camera_glyph(eye,R,length=.20):
 half=length*math.tan(math.radians(HFOV)/2);vertical=half*9/16
 local=np.array([[0,0,0],[-half,-vertical,-length],[half,-vertical,-length],[half,vertical,-length],[-half,vertical,-length]])
 return local@R.T+eye

@functools.lru_cache(maxsize=1)
def whole_framing():return d.fitting(LAST,(560,484),YAW,ELEV,pad=18)

def camera_at(t):
 envelope=math.sin(math.pi*t)**2
 eye=EYE+R[:,0]*(.025*envelope)-R[:,2]*(.035*envelope)+R[:,1]*(.008*math.sin(2*math.pi*t)*envelope)
 return eye,look_at(eye)

@functools.lru_cache(maxsize=COUNT)
def whole_image(i):return ortho(i,(560,484),framing=whole_framing())

def compose(i,t=None,show_gate=False):
 eye,rr=(EYE,R) if t is None else camera_at(t)
 interior,rec=v.perspective(i,(1276,718),eye,rr,HFOV,ss=2)
 whole,global_rec=whole_image(i);whole=whole.copy();g=ImageDraw.Draw(whole);mid,scale=whole_framing()
 verts=camera_glyph(eye,rr);projected,_=b.project(verts,(560,484),YAW,ELEV,mid,scale)
 for a,k in [(0,1),(0,2),(0,3),(0,4),(1,2),(2,3),(3,4),(4,1)]:g.line([tuple(projected[a]),tuple(projected[k])],fill=COL[2],width=2)
 im=Image.new('RGB',(1920,1080),'white');im.paste(whole,(24,188));im.paste(interior,(604,172));draw=ImageDraw.Draw(im)
 draw.text((40,28),'CC-STream3R',font=font(40,True),fill=INK)
 draw.text((390,41),'Streaming indoor reconstruction',font=font(28),fill=MUTED)
 draw.text((1880,42),'HM3D / RGB-D',font=font(24),fill=MUTED,anchor='ra')
 draw.text((40,130),'Accumulating geometry',font=font(27,True),fill=INK)
 draw.text((604,130),'Inside the reconstructed room',font=font(27,True),fill=INK)
 draw.rectangle((603,171,1880,890),outline=RULE,width=1)
 draw.line((58,677,86,677),fill=COL[2],width=3);draw.text((98,665),'Interior display camera',font=font(21),fill=MUTED)
 x,y=58,743;rgb=Image.open(DATA/'observations'/f'rgb_{i:03d}.png').convert('RGB').resize((384,216),Image.Resampling.LANCZOS);im.paste(rgb,(x,y))
 draw.rectangle((x,y,x+384,y+216),outline=COL[0],width=2)
 draw.text((x,y-31),'Current RGB-D input',font=font(23),fill=INK)
 draw.text((x+376,y+9),f'{i+1:02d} / {COUNT}',font=font(22,True),fill='white',anchor='ra',stroke_width=1,stroke_fill=INK)
 draw.text((1880,924),'Known intrinsics; predicted depth preserved',font=font(25),fill=INK,anchor='ra')
 if show_gate and not v.M['rows'][i]['accepted']:draw.text((604,924),'Geometry retained',font=font(23),fill=COL[0])
 for k in range(COUNT):
  step=1840/COUNT;xx=40+k*step;draw.rounded_rectangle((xx,1001,xx+step-6,1005),radius=2,fill=COL[2] if k<=i else '#E3E9ED')
 draw.text((40,1034),'Same predicted depths; calibrated camera rays',font=font(21),fill=MUTED)
 draw.text((1880,1034),'Simulator camera sweep / edited playback',font=font(21),fill=MUTED,anchor='ra')
 return im,dict(local=rec,global_view=global_rec,display_camera_drawn=True)

def animate():
 v.load();out=ROOT/'deliverables';out.mkdir(exist_ok=True)
 plan=[(LAST,None,'preview',1)]*30
 for k in range(10):plan.append((LAST,None,'fade-out',1-(k+1)/10))
 plan.extend([(0,None,'replay',0)]*8)
 for k in range(10):plan.append((0,None,'fade-in',(k+1)/10))
 plan.extend([(0,None,'stream',1)]*20)
 for i in range(1,COUNT):plan.extend([(i,None,'stream',1)]*8)
 plan.extend([(LAST,None,'inspect',1)]*15)
 for k in range(150):plan.append((LAST,(k+1)/150,'inspect',1))
 plan.extend([(LAST,None,'preview',1)]*24)
 sys.path.insert(0,'D:/Desktop/Nav3R/tools/teaser_runtime');import imageio_ffmpeg
 ff=imageio_ffmpeg.get_ffmpeg_exe();video=out/f'{NAME}.mp4';log=(ROOT/'encode.log').open('wb')
 proc=subprocess.Popen([ff,'-y','-f','rawvideo','-vcodec','rawvideo','-s','1920x1080','-pix_fmt','rgb24','-r','30','-i','-',
   '-an','-c:v','libx264','-crf','16','-preset','fast','-pix_fmt','yuv420p','-movflags','+faststart',str(video)],stdin=subprocess.PIPE,stderr=log)
 records=[];timeline=[];cache={};samples=[];sampleids=np.linspace(0,len(plan)-1,12).astype(int)
 try:
  for n,(i,t,phase,alpha) in enumerate(plan):
   gate=phase=='stream';key=(i,t,gate)
   if key not in cache:
    im,rec=compose(i,t,gate)
    if len(cache)>COUNT+3:cache.clear()
    cache[key]=im;records.append(dict(frame=n,**rec))
   im=cache[key]
   if phase in ['fade-in','fade-out','replay']:
    blank=Image.new('RGB',(1920,1080),'white');draw=ImageDraw.Draw(blank);draw.text((40,28),'CC-STream3R',font=font(40,True),fill=INK)
    draw.text((960,530),f'Replay: {COUNT} RGB-D observations',font=font(31),fill=MUTED,anchor='mm');im=Image.blend(blank,im,alpha)
   proc.stdin.write(im.tobytes());timeline.append(dict(frame=n,source_view=i+1,point_observations=v.ENDS[i],phase=phase,display_motion_t=t,alpha=alpha))
   if n in sampleids:samples.append(im.resize((768,432),Image.Resampling.LANCZOS))
   if n%60==0:print('FRAME',n,'/',len(plan),flush=True)
 finally:proc.stdin.close()
 code=proc.wait();log.close();assert code==0
 filt='fps=15,scale=1280:-1:flags=lanczos';palette=ROOT/'palette.png'
 subprocess.run([ff,'-y','-i',str(video),'-vf',filt+',palettegen=max_colors=256:stats_mode=full','-frames:v','1',str(palette)],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
 subprocess.run([ff,'-y','-i',str(video),'-i',str(palette),'-lavfi',filt+'[v];[v][1:v]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle','-loop','0',str(out/f'{NAME}.gif')],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
 contact=Image.new('RGB',(1536,2592),'white')
 for j,im in enumerate(samples):contact.paste(im,((j%2)*768,(j//2)*432))
 contact.save(ROOT/'motion_contact.png')
 (ROOT/'animation_manifest.json').write_text(json.dumps(dict(frames=len(plan),fps=30,duration_seconds=len(plan)/30,resolution=[1920,1080],
  source_observations=COUNT,source_geometry_modified=True,known_sensor_intrinsics_corrected=True,predicted_depth_preserved=True,source_decimated=False,source_colors_modified=False,geometry_interpolation=False,section_plane=None,
  explanation='Known-sensor-intrinsics re-export of unchanged model-predicted depths; all accepted points, colors and confidence preserved. Not the original estimated-intrinsics export, not a new navigation experiment. Full corrected cloud in fixed-scale overview plus finite-frustum interior render.',plan=timeline,renders=records),indent=2))
 print('ANIMATION_COMPLETE',len(plan)/30,flush=True)

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('action',choices=['static','animate','poster']);ap.add_argument('--round',type=int,default=1);a=ap.parse_args()
 if a.action=='static':static(a.round)
 elif a.action=='animate':animate()
 else:
  v.load();im,rec=compose(LAST);im.save(ROOT/'poster.png');(ROOT/'poster_camera.json').write_text(json.dumps(rec,indent=2))
