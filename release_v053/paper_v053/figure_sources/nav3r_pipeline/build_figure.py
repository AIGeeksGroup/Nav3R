"""Fixed original layout, restyled with Nav-R1 serif type, rounded blocks and open arrows."""
from pathlib import Path
import io, json, base64, math
from xml.sax.saxutils import escape
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader

OUT=Path(__file__).resolve().parent
W,H=1817,846
S=504/W
for n,f in [('A','times.ttf'),('AB','timesbd.ttf'),('T','times.ttf'),('TI','timesi.ttf')]:
    pdfmetrics.registerFont(TTFont(n,'C:/Windows/Fonts/'+f))
c=canvas.Canvas(str(OUT/'nav3r_pipeline.pdf'),pagesize=(W*S,H*S),initialFontName='A',initialFontSize=18,pageCompression=1)
c.setTitle('Nav3R overall pipeline - point-semantic proposals and gated insertion (v052)')
c.setAuthor('');c.scale(S,S)
svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="504pt" height="{H*S}pt" viewBox="0 0 {W} {H}">',
 '<title>Nav3R overall pipeline</title>',
 '<desc>Original vector composition retained; bitmap inserts replaced using one audited scene and episode. Nav-R1-inspired serif typography, lightly rounded borderless blocks, pastel colors and open arrowheads. Native vector diagram with embedded complex bitmap subfigures.</desc>']
texts=[];segments=[];images=[];missing_glyphs=[];image_frames={}
replay_geometry=json.loads((OUT/'assets/overlay_geometry.json').read_text(encoding='utf-8'))
v033_geometry={'local':replay_geometry['local_projection'],'candidate_world':replay_geometry['candidate_world']}
ink='#111111';black='#151515';gray='#777777'
blue='#DCECF7';blue2='#A9CCE5';purple='#DED7EB';purple2='#C3A2D9';green='#A9CE8C';yellow='#F6D675'

# Style substitutions only; block footprints and the composition below are fixed.
fill_map={
 '#F5F7F9':'#EFEFEF', '#F8FAFD':'#F7F7F7', '#F7FAFC':'#F6F6F6',
 '#EEECE7':'#E5E5E5', '#FBF0DA':'#FADBC4', '#FCF2DE':'#FFF4D2',
 '#EBF4E5':'#E9F2E1', '#D1DCEF':'#C7DCEE', '#B4C8E4':'#ACCAE5',
 '#F3F1F9':'#F7DFCA', '#FBEDD4':'#FCE9CE', '#F8FAFC':'#F0F0F0',
 '#FFF6E8':'#FCE9D9', '#E8F1FB':'#DCEBF7', '#D9E5F3':'#C8DEF0',
 '#E9F1F9':'#E2EDF6', '#EDF3F9':'#E4EEF6', '#F0F6EB':'#ECF3E5',
 '#EAF2FB':'#E1EDF7',
}

def module_shadow(x,y,w,h,radius):
    # Soft shadows remain vector contours in SVG and PDF, without raster filters.
    svg.append('<g class="module-shadow" aria-hidden="true">')
    c.saveState()
    for spread,opacity in [(6,.012),(5,.016),(4,.020),(3,.025),(2,.030),(1,.035),(0,.040)]:
        xx=x+2.5-spread;yy=y+4-spread;ww=w+2*spread;hh=h+2*spread
        rr=radius+spread
        svg.append(f'<rect x="{xx}" y="{yy}" width="{ww}" height="{hh}" rx="{rr}" fill="#26313C" fill-opacity="{opacity}" stroke="none"/>')
        c.setFillColor(HexColor('#26313C'));c.setFillAlpha(opacity)
        c.roundRect(xx,H-yy-hh,ww,hh,rr,fill=1,stroke=0)
    c.restoreState();svg.append('</g>')

def box(x,y,w,h,fill='#F5F8FC'):
    fill=fill_map.get(fill,fill)
    cylinder_body=(x,y,w,h)==(1014,251,94,87)
    radius=0 if (x==0 and y==0 and w==W) or cylinder_body else min(12, min(w,h)*.16)
    flat_fills={'#FFFFFF','#EFEFEF','#E5E5E5','#F7F7F7','#F6F6F6','#F0F0F0','#C7DCEE'}
    if w>=65 and 45<=h<=285 and fill not in flat_fills and not cylinder_body:
        module_shadow(x,y,w,h,radius)
    svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{fill}" stroke="none"/>')
    c.setFillColor(HexColor(fill));c.roundRect(x,H-y-h,w,h,radius,fill=1,stroke=0)

def text(x,y,s,size=17,bold=False,italic=False,anchor='middle',color=black):
    size=size*(1.0 if italic else 1.05)
    font='AB' if bold else 'TI' if italic else 'A'
    for ch in s:
        if ord(ch) not in pdfmetrics.getFont(font).face.charWidths:
            missing_glyphs.append(dict(text=s,char=ch,font=font))
    width=pdfmetrics.stringWidth(s,font,size)
    left=x-width/2 if anchor=='middle' else x
    family='Times New Roman, serif'
    svg.append(f'<text x="{x}" y="{y}" font-family="{family}" font-size="{size}" font-weight="{"bold" if bold else "normal"}" font-style="{"italic" if italic else "normal"}" text-anchor="{anchor}" fill="{color}">{escape(s)}</text>')
    c.setFont(font,size);c.setFillColor(HexColor(color));c.drawString(left,H-y,s)
    texts.append(dict(text=s,x=left,y=y-.78*size,w=width,h=.97*size))

def label(x,y,w,h,lines,size=17,bold=False,fill=None):
    if fill:box(x,y,w,h,fill)
    first=y+h/2-(len(lines)-1)*(size+2)/2+size*.32
    for i,s in enumerate(lines):text(x+w/2,first+i*(size+2),s,size,bold)

def path(points,color=None,width=2.0,dash=False,arrow=True):
    if color is None:
        # Lavender for geometry/readout; powder blue for reconstruction and policy.
        color='#B69CD3' if 630<=points[0][0]<=1155 else '#91B9DF'
    segments.extend(zip(points,points[1:]));d='M '+' L '.join(f'{x},{y}' for x,y in points)
    svg.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round"'+(' stroke-dasharray="6 4"' if dash else '')+'/>')
    c.setLineWidth(width);c.setLineCap(1);c.setLineJoin(1);c.setStrokeColor(HexColor(color));c.setDash([6,4] if dash else [])
    p=c.beginPath();p.moveTo(points[0][0],H-points[0][1])
    for x,y in points[1:]:p.lineTo(x,H-y)
    c.drawPath(p);c.setDash([])
    if arrow:
        (a,b),(x,y)=points[-2:];ang=math.atan2(y-b,x-a)
        pts=[(x-7*math.cos(ang)+4*math.sin(ang),y-7*math.sin(ang)-4*math.cos(ang)),(x,y),(x-7*math.cos(ang)-4*math.sin(ang),y-7*math.sin(ang)+4*math.cos(ang))]
        svg.append('<path d="M '+' L '.join(f'{u},{v}' for u,v in pts)+f'" fill="none" stroke="{color}" stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round"/>')
        p=c.beginPath();p.moveTo(pts[0][0],H-pts[0][1]);p.lineTo(pts[1][0],H-pts[1][1]);p.lineTo(pts[2][0],H-pts[2][1]);c.drawPath(p)

def polygon(pts,fill):
    svg.append('<polygon points="'+' '.join(f'{x},{y}' for x,y in pts)+f'" fill="{fill}" stroke="none"/>')
    p=c.beginPath();p.moveTo(pts[0][0],H-pts[0][1])
    for x,y in pts[1:]:p.lineTo(x,H-y)
    p.close();c.setFillColor(HexColor(fill));c.drawPath(p,fill=1,stroke=0)

def ellipse(x,y,rx,ry,fill=None,stroke=None,width=1.3):
    svg.append(f'<ellipse cx="{x}" cy="{y}" rx="{rx}" ry="{ry}" fill="{fill or "none"}" stroke="{stroke or "none"}" stroke-width="{width}"/>')
    if fill:c.setFillColor(HexColor(fill))
    if stroke:c.setStrokeColor(HexColor(stroke))
    c.setLineWidth(width);c.ellipse(x-rx,H-y-ry,x+rx,H-y+ry,fill=bool(fill),stroke=bool(stroke))

def encoder(x,y,w,h,lines):
    fill='#FFE9A6' if 'RGB' in lines else '#DFEED3' if 'Hint' in lines else '#ECC8E8'
    if 'Hint' in lines:
        # The rounded rectangle must not cover the preceding hint-token row.
        y+=20;h-=20
    box(x,y,w,h,fill)
    label(x,y,w,h,lines,17)

def tokens(x,y,cols,size=22,gap=8):
    for i,col in enumerate(cols):box(x+i*(size+gap),y,size,size,col)

def image(name,x,y,w,h):
    p=OUT/'assets'/f'{name}.png';raw=p.read_bytes()
    reader=ImageReader(io.BytesIO(raw));iw,ih=reader.getSize()
    scale=min(w/iw,h/ih);dw,dh=iw*scale,ih*scale
    x,y=x+(w-dw)/2,y+(h-dh)/2;w,h=dw,dh
    href='data:image/png;base64,'+base64.b64encode(raw).decode('ascii')
    svg.append(f'<image id="bitmap-{len(images)}-{name}" x="{x}" y="{y}" width="{w}" height="{h}" href="{href}"/>')
    c.drawImage(reader,x,H-y-h,w,h,mask='auto')
    images.append(dict(name=name,x=x,y=y,w=w,h=h))
    image_frames[name]=(x,y,w,h)

def project(point,view,frame):
    q=[sum((point[i]-view['center'][i])*view['basis'][i][j] for i in range(3)) for j in range(2)]
    lo,hi,bot,top=view['limits'];x,y,w,h=frame
    return (x+(q[0]-lo)/(hi-lo)*w,y+(top-q[1])/(top-bot)*h)

def proposal_overlay():
    # v046: the same local crop now shows one goal-cluster proposal: a dashed 3D box around the same
    # candidate centre (exact projection of a 1.1 x 0.9 x 1.1 m box), replacing the three readout shells.
    frame=image_frames['shell_neighborhood'];view=v033_geometry['local'];center=v033_geometry['candidate_world']
    svg.append('<defs><clipPath id="shell-clip"><rect x="660" y="523" width="243" height="239"/></clipPath></defs><g clip-path="url(#shell-clip)">')
    c.saveState();p=c.beginPath();p.rect(660,H-523-239,243,239);c.clipPath(p,stroke=0,fill=0)
    hx,hy,hz=.55,.45,.55
    corners=lambda dy:[project([center[0]+sx*hx,center[1]+dy,center[2]+sz*hz],view,frame) for sx,sz in [(-1,-1),(1,-1),(1,1),(-1,1),(-1,-1)]]
    bottom,top=corners(-hy),corners(hy)
    path(bottom,"#D69257",1.7,dash=True,arrow=False);path(top,"#D69257",1.7,dash=True,arrow=False)
    for a,b in zip(bottom[:4],top[:4]):path([a,b],"#D69257",1.7,dash=True,arrow=False)
    xx,yy=project(center,view,frame);ellipse(xx,yy,4,4,'#D69257','#FFFFFF',1.4)
    c.restoreState();svg.append('</g>')
    tx=max(x for x,_ in top);ty=min(y for _,y in top)
    box(tx+3,ty-21,30,23,'#FFFFFF')
    text(tx+18,ty-3,'qₖ',17,italic=True)

def navigation_overlay():
    frame=image_frames['navigation_scene'];view=replay_geometry['navigation_projection']
    xx,yy,ww,hh=frame
    svg.append(f'<defs><clipPath id="nav-clip"><rect x="{xx}" y="{yy}" width="{ww}" height="{hh}"/></clipPath></defs><g clip-path="url(#nav-clip)">')
    c.saveState();clip=c.beginPath();clip.rect(xx,H-yy-hh,ww,hh);c.clipPath(clip,stroke=0,fill=0)
    trail=[project(p,view,frame) for p in replay_geometry['navigation_trail']]
    path(trail,'#FFFFFF',3.6,arrow=False);path(trail,'#367BA7',1.8,arrow=False)
    start=project(replay_geometry['navigation_agent'],view,frame);end=project(replay_geometry['navigation_waypoint'],view,frame)
    path([start,end],'#D69257',1.5,dash=True)
    ellipse(*start,3,3,'#367BA7','#FFFFFF',1.)
    ellipse(*end,4,4,'#D69257','#FFFFFF',1.)
    c.restoreState();svg.append('</g>')
    text(1691,807,'Selected waypoint',12,color=gray)

def lock(x,y):
    # Native vector lock, preserving the original small frozen-state symbol.
    box(x,y+8,12,10,'#E7EFF8')
    path([(x,y+8),(x+12,y+8),(x+12,y+18),(x,y+18),(x,y+8)],ink,1,arrow=False)
    svg.append(f'<path d="M {x+3},{y+8} V {y+4} C {x+3},{y-1} {x+9},{y-1} {x+9},{y+4} V {y+8}" fill="none" stroke="{ink}" stroke-width="1"/>')
    p=c.beginPath();p.moveTo(x+3,H-y-8);p.lineTo(x+3,H-y-4);p.curveTo(x+3,H-y+1,x+9,H-y+1,x+9,H-y-4);p.lineTo(x+9,H-y-8);c.setStrokeColor(HexColor(ink));c.setLineWidth(1);c.drawPath(p)
    ellipse(x+6,y+12,1,1,ink)

def depth_symbol(x,y,s='Dₜ',size=20):
    text(x,y,s,size,italic=True)
    left=x-pdfmetrics.stringWidth(s,'TI',size)/2
    mid=left+pdfmetrics.stringWidth('D','TI',size)/2
    # Native accent avoids a font-dependent combining circumflex.
    path([(mid-3,y-size*.82),(mid,y-size*.96),(mid+3,y-size*.82)],black,.9,arrow=False)

box(0,0,W,H,'#FFFFFF')
# Same input strip and three section footprints. Only fills and outlines change.
box(15,8,610,146,'#F5F7F9')
box(10,188,618,649,'#F8FAFD');box(641,188,489,649,'#F8FAFD');box(1145,188,646,649,'#F8FAFD')
box(20,229,598,600,'#FFFFFF');box(650,229,471,600,'#FFFFFF');box(1155,229,626,600,'#FFFFFF')
text(28,32,'RGB-D observations (streaming)',24,bold=True,anchor='start')
image('input_rgb',33,44,140,79);image('input_depth',186,44,142,79)
text(103,143,'Iₜ',22,italic=True);text(255,143,'Dₜ',22,italic=True)
label(342,48,133,75,['K (intrinsics)'],22,fill='#EEECE7')
label(489,48,119,75,['T (pose)'],22,fill='#EEECE7')
# Fill the unused header with existing, manuscript-supported policy inputs.
box(641,8,489,146,'#F5F7F9')
text(655,32,'Candidate construction (shared with baseline)',21,bold=True,anchor='start')
label(660,47,205,39,['RGB-D object memory'],18,fill='#E3EDD8')
label(660,100,205,39,['Occupancy / frontiers'],18,fill='#DCE7F1')
label(910,47,200,39,['Object candidates'],18,fill='#D2E4BD')
label(910,100,200,39,['Frontier candidates'],18,fill='#BDD4E6')
path([(625,96),(643,96),(643,67),(660,67)])
path([(643,96),(643,120),(660,120)])
path([(865,67),(910,67)]);path([(865,120),(910,120)])
path([(1110,67),(1130,67),(1130,158),(1438,158)],arrow=False)
path([(1110,120),(1130,120)],arrow=False)
box(1145,8,400,146,'#F5F7F9')
text(1159,32,'Policy inputs',22,bold=True,anchor='start')
box(1159,49,202,87,'#F8FAFC')
label(1159,49,202,42,['RGB-D tokens','(from current view)'],18)
tokens(1190,104,[yellow,yellow,green],22,8);text(1290,122,'…',22);tokens(1312,104,[green],22)
label(1380,49,146,87,['Goal category','“chair”'],19.5,fill='#FBF0DA')
path([(1260,136),(1260,158)],arrow=False)
path([(1453,136),(1453,186)],'#D69257',1.6)
# Explanatory key is spatially separate from the task input and has no connectors.
box(1559,8,232,146,'#F5F7F9')
text(1574,32,'Legend',22,bold=True,anchor='start')
tokens(1575,46,[yellow],16);text(1602,60,'RGB',17,anchor='start')
tokens(1575,74,[green],16);text(1602,88,'Depth hints',17,anchor='start')
tokens(1575,102,[blue2],16);text(1602,116,'State / features',17,anchor='start')
tokens(1575,130,[purple2],16);text(1602,144,'3D content',17,anchor='start')
text(1640,169,'Action → next observation',17,color=gray)
path([(1762,640),(1803,640),(1803,177),(633,177),(633,144),(625,144)],dash=True)
path([(315,154),(315,186)])
path([(315,166),(1438,166),(1438,186)])
path([(896,166),(896,186)])
path([(1438,158),(1438,166)],arrow=False)
text(28,217,'(a)  Confidence-conditioned streaming reconstruction',21.5,bold=True,anchor='start')
text(653,217,'(b)  Persistent geometry memory',22,bold=True,anchor='start')
text(1158,217,'(c)  Frozen policy with gated proposal insertion',21,bold=True,anchor='start')

# (a) All original reconstruction inputs, alternative priors, tokens, cache and outputs.
text(29,252,'RGB views',17,bold=True,anchor='start');text(125,252,'Iₜ',17,italic=True)
image('rgb_a',29,265,69,54);text(110,294,'…',21);image('rgb_b',123,265,75,54)
encoder(233,244,109,85,['RGB','Encoder'])
path([(198,289),(233,289)]);path([(342,289),(466,289)])
text(530,255,'RGB tokens',17);text(530,276,'Fₜᴵ',19,italic=True)
tokens(474,289,[yellow]*4,size=22,gap=8)
box(40,343,448,130,'#F7FAFC')
box(49,358,217,103,'#FCF2DE')
label(49,363,217,36,['Sparse-view geometric prior','(offline)'],16,bold=False)
image('prior_a',62,402,79,53);text(159,430,'…',21);image('prior_b',175,402,77,53)
box(320,358,158,103,'#EBF4E5')
label(320,362,158,36,['Sensor depth','(online)'],16)
image('sensor_depth',344,402,114,52)
text(290,417,'OR',18,bold=True)
path([(288,329),(288,341),(163,341),(163,358)])
path([(170,461),(170,497),(188,497),(188,535)])
path([(366,461),(366,497),(311,497),(311,549)])
text(253,499,'[D, M, C] hints',16)
tokens(215,507,[green],22);text(254,524,'…',23);tokens(272,507,[green],22)
encoder(108,515,131,76,['Hint','PatchEmbed'])
path([(239,563),(297,563)])
ellipse(311,563,14,14,'#EDF4FB',ink)
# Geometric plus: its center exactly matches the circle, independent of font metrics.
path([(304,563),(318,563)],ink,1.5,arrow=False)
path([(311,556),(311,570)],ink,1.5,arrow=False)
path([(325,563),(347,563)])
text(395,528,'Hint tokens',16);text(396,547,'Fₜᴴ',19,italic=True)
tokens(353,552,[green]*3,22,8)
path([(444,563),(490,563)])
tokens(496,552,[yellow,green,green,purple2],22,5)
text(548,542,'Fₜ',20,italic=True)
path([(515,311),(515,542)])
path([(594,300),(605,300),(605,615)])
path([(543,574),(543,607),(485,607)])
path([(311,577),(311,599)])
box(87,599,389,96,purple)
text(281,622,'Causal streaming backbone',18,bold=True)
box(103,635,120,50,'#D1DCEF')
box(110,640,13,40,'#B4C8E4');box(203,640,13,40,'#B4C8E4')
label(124,635,78,49,['Causal','Attention'],16)
box(289,635,120,50,'#D1DCEF')
box(296,640,13,40,'#B4C8E4');box(389,640,13,40,'#B4C8E4')
label(310,635,78,49,['Causal','Attention'],16)
path([(223,661),(243,661)]);text(256,667,'…',22);path([(270,661),(289,661)])
tokens(32,629,[yellow,yellow],22,2);tokens(32,659,[green,green],22,2)
text(55,618,'Fₜ',20,italic=True);path([(77,652),(97,652)])
box(435,619,178,69,'#F3F1F9')
label(435,622,178,34,['Feature cache','(accepted tokens)'],16)
tokens(445,660,[yellow,green,green],21,6);text(540,677,'…',21);tokens(557,660,[purple2,purple2],21,6)
path([(264,695),(264,704),(53,704),(53,687)])
path([(565,688),(565,709),(134,709),(134,723)])
path([(435,661),(409,661)],dash=True)
text(129,737,'Reconstructed depth',17);depth_symbol(223,737,size=18)
text(399,737,'Confidence',17);text(459,737,'Cₜ',18,italic=True)
image('reconstructed_scene',35,747,157,73)
image('reconstructed_depth',200,750,108,66)
image('confidence',346,750,131,64)
path([(309,782),(326,782),(326,824),(640,824)])

# (b) Upper admission and memory; lower detailed three-shell readout.
depth_symbol(705,276,'Dₜ, Cₜ',22)
image('memory_depth',659,287,50,39);image('memory_conf',715,287,47,39)
label(782,254,171,69,['Align / check / commit','(Nav3R)'],17,fill=blue)
path([(762,289),(782,289)]);path([(953,289),(1013,289)])
text(983,265,'Accept',16)
box(1014,251,94,87,purple)
ellipse(1061,251,47,11,purple2)
ellipse(1061,338,47,10,purple)
text(1061,287,'Point',17);text(1061,311,'memory',17);text(1061,332,'M',20,italic=True)
image('accepted_scene',656,333,240,131)
mx,my=project(replay_geometry['candidate_world'],replay_geometry['memory_projection'],image_frames['accepted_scene'])
ellipse(mx,my,3.5,3.5,'#D69257','#FFFFFF',1.1)
path([(983,290),(983,412)],dash=True)
path([(984,301),(1013,301)],dash=True)
label(893,411,163,41,['Reject','(keep old memory)'],16)
# v046: bounded retention protects high-confidence goal points (M5t09: LRU at the cap, goal voxels kept first).
text(1061,367,'Goal-protected',15);text(1061,384,'LRU retention',15)
path([(1061,392),(1061,476)])
module_shadow(653,478,465,347,12)
box(653,478,465,347,'#EDF3F8')
text(660,504,'Point-semantic goal proposals',19,bold=True,anchor='start')
image('shell_neighborhood',660,523,243,239)
# v052: the dashed q_k box was a fixed-size box drawn around a frozen MTU3D candidate, not a real proposal, so it is removed;
# the crop now shows only retained memory points.
encoder(916,515,96,62,['Fine-tuned','PTv3'])
path([(903,547),(915,547)])
text(1024,523,'pⱼ',19,italic=True)
tokens(1030,510,[blue2]*3,21,6);tokens(1030,536,[blue2]*3,21,6)
path([(1064,557),(1064,586)])
box(931,586,178,80,'#FBEDD4')
text(940,608,'Head: per-point goal pⱼ',14.5,anchor='start')
text(940,625,'Clusters: pⱼ > 0.5, 0.1 m',14.5,anchor='start')
text(953,641,'≥ 30 points, top 16',14.5,anchor='start')
text(940,658,'Stats + geometry + PTv3',14.5,anchor='start')
path([(1021,666),(1021,688)])
box(936,688,169,72,purple)
label(946,692,149,35,['Cluster','verifier'],16)
tokens(959,733,[purple2,purple2,purple2],23,25)
path([(971,756),(971,779)]);path([(1020,756),(1020,779)]);path([(1070,756),(1070,779)])
tokens(959,779,[blue2,blue2,blue2],23,25)
text(1024,821,'qₖ',21,italic=True)
path([(1105,719),(1155,719),(1155,423),(1182,423)])

# (c) Compact aligned policy stages; all original computational nodes retained.
box(1182,244,394,68,blue)
# v052: the frozen policy runs all of its layers unchanged; nothing is injected between layers.
text(1379,267,'Frozen MTU3D policy (all layers)',18)
label(1200,279,118,26,['Self-Attn'],17,fill=blue2)
label(1438,279,118,26,['Self-Attn'],17,fill=blue2)
path([(1318,292),(1350,292)]);text(1379,298,'…',22);path([(1406,292),(1438,292)])
text(1188,348,'Candidate state  hᵢ',17,anchor='start')
path([(1379,312),(1379,334)])
tokens(1369,334,[blue2]*3,20,7);text(1469,351,'…',22);tokens(1502,334,[blue2],20)
# v046: the frozen policy runs unmodified (right column); the verified proposal passes the gate (left column)
# and is inserted as one extra object candidate, otherwise the frozen output is kept.
path([(1379,354),(1379,371),(1484,371),(1484,393)])
box(1182,393,184,70,'#E9F2DF');box(1392,393,184,70,'#E7E8EB')
lock(1402,402)
label(1203,399,142,32,['Verified proposal','(cluster box)'],17)
label(1420,399,150,32,['Frozen heads','(Decision, Ground)'],17)
tokens(1240,441,[purple2,purple2,blue2],18,7)
tokens(1425,441,[blue2]*5,18,7)
path([(1274,463),(1274,488)]);path([(1484,463),(1484,488)])
box(1182,488,184,68,'#E9F2DF')
label(1182,492,184,60,['Persistence','(2 decisions, 1 m)'],16)
# v052: the frozen outputs (Decision d0, Ground logits l0) replace the old layer-4+ block.
box(1392,488,184,68,'#E6E0EF')
lock(1402,496)
text(1494,512,'Frozen outputs',18)
label(1400,523,82,27,['Decision d⁰'],14,fill='#C9BADD')
label(1488,523,82,27,['Ground ℓ⁰'],14,fill='#F0D9B6')
path([(1274,556),(1274,578)]);path([(1484,556),(1484,578)])
# v052: the gate compares q with the Platt-calibrated largest frozen object Ground logit, as in Eq. (6).
label(1182,578,184,46,['Confidence gate','q ≥ 0.6,  q > P(ℓ*)'],16,fill='#D9EACB')
label(1392,578,184,46,['Top object logit ℓ*'],16,fill='#DADDE2')
path([(1274,624),(1274,644)]);path([(1484,624),(1484,644)])
label(1182,644,184,46,['Extra object candidate','Decision := object'],16,fill='#F0F6EB')
label(1392,644,184,46,['Platt calibration','P(ℓ*)'],16,fill='#F1F2F4')
path([(1392,667),(1378,667),(1378,601),(1366,601)])
path([(1274,690),(1274,702),(1228,702),(1228,734),(1249,734)])
# v052: the frozen outputs feed the rejection branch directly.
path([(1576,522),(1585,522),(1585,734),(1509,734)])
label(1249,712,260,45,['Gated insertion','else frozen ℓ⁰, d⁰'],17,fill='#F7D9B8')
path([(1379,757),(1379,785)])
label(1275,785,208,29,['Selected ground logits'],16,fill='#F3E6D4')
path([(1483,800),(1592,800),(1592,380),(1606,380)])
path([(1592,639),(1606,639)])
box(1606,244,170,282,'#F0F6EB')
label(1611,248,160,59,['Object-candidate','ranking','(understanding)'],16,bold=False)
image('ranking_scene',1614,314,154,129)
rx,ry,rw,rh=image_frames['ranking_scene'];crop=replay_geometry['ranking_scene_crop'];uv=replay_geometry['ranking_scene_candidate_pixel']
px=rx+(uv[0]-crop[0])/(crop[2]-crop[0])*rw;py=ry+(uv[1]-crop[1])/(crop[3]-crop[1])*rh
ellipse(px,py,3.2,3.2,'#D69257','#FFFFFF',1.1)
image('object_1',1620,462,38,38);image('object_2',1672,462,38,38);image('object_3',1724,462,38,38)
text(1639,455,'1.',15,color='#B96929',bold=True);text(1691,455,'2.',15);text(1743,455,'3.',15)
path([(1619,461),(1659,461),(1659,501),(1619,501),(1619,461)],'#D69257',1.5,arrow=False)

box(1606,550,170,264,'#EAF2FB')
label(1611,562,160,40,['Waypoint / follower /','action (navigation)'],16)
image('navigation_scene',1618,621,142,174)
navigation_overlay()
# v046: reconstruction confidence no longer feeds the readout keys, so the Confidence -> per-shell attention connector is removed.

c.showPage();c.save();svg.append('</svg>')
(OUT/'nav3r_pipeline.svg').write_text('\n'.join(svg),encoding='utf-8')
overlaps=[]
for i,a in enumerate(texts):
    for b in texts[i+1:]:
        if min(a['x']+a['w'],b['x']+b['w'])>max(a['x'],b['x']) and min(a['y']+a['h'],b['y']+b['h'])>max(a['y'],b['y']):overlaps.append([a['text'],b['text']])
cross=[]
for (x1,y1),(x2,y2) in segments:
    for t in texts:
        if (x1==x2 and t['x']<x1<t['x']+t['w'] and max(y1,y2)>t['y'] and min(y1,y2)<t['y']+t['h']) or (y1==y2 and t['y']<y1<t['y']+t['h'] and max(x1,x2)>t['x'] and min(x1,x2)<t['x']+t['w']):cross.append(t['text'])
report=dict(texts=len(texts),embedded_bitmap_subfigures=len(images),overlaps=overlaps,connector_text_crossings=cross,missing_glyphs=missing_glyphs,inside_canvas=all(t['x']>=0 and t['x']+t['w']<=W and t['y']>=0 and t['y']+t['h']<=H for t in texts))
(OUT/'geometry_audit.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps(report,ensure_ascii=False))
