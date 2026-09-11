"""One fact-grounded figure, bilingual review candidates; no manuscript writes."""
from pathlib import Path
import math, json, base64, hashlib, argparse
from xml.sax.saxutils import escape
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import toColor as HexColor
from PIL import Image

HERE=Path(__file__).resolve().parent
W,H=1800,960
SCALE=504/W
INK='#253341'; GRAY='#69737C'; RULE='#CFD8DF'; BLUE='#276C94'
ORANGE='#A3663D'; GREEN='#5B8241'; VIOLET='#7574AF'
PEACH='#EFAC7E'; SAGE='#A9CF89'; LAVENDER='#ABADE5'
for name,file in [('T','times.ttf'),('TB','timesbd.ttf'),('CN','simsun.ttc'),('TI','timesi.ttf')]:
    pdfmetrics.registerFont(TTFont(name,'C:/Windows/Fonts/'+file,subfontIndex=0))
P=json.loads((HERE/'provenance.json').read_text())

class Figure:
    def __init__(self,zh,out):
        self.zh=zh; self.out=out; self.boxes=[]; self.n=0; self.arrows=[]; self.geometry={}
        self.stem='nav3r_fig3_refined_'+('zh' if zh else 'en')
        self.c=canvas.Canvas(str(out/(self.stem+'.pdf')),pagesize=(504,H*SCALE),initialFontName='T',initialFontSize=9)
        self.c.setTitle('Nav3R Figure 3 candidate: real ObjectNav memory and local evidence')
        self.c.setAuthor('Nav3R authors');self.c.scale(SCALE,SCALE)
        self.svg=[f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
                  '<title>Nav3R: real ObjectNav geometry, local readout, and same-state arbitration</title>',
                  '<desc>Real replay observations and reconstructed geometry; editable labels and mechanism. Object candidate #24 comes from the recorded candidate set at action step 43 in scene mL8ThkuaVTM. It illustrates local readout and is not the selected action waypoint. Rings are horizontal sections of spherical neighborhoods, not attention weights. The recorded early guard retains frozen Ground at this step.</desc>']
    def ident(self,prefix): self.n+=1;return f'{prefix}-{self.n}'
    def text(self,x,y,en,zh=None,size=32,color=INK,bold=False,anchor='start',italic=False,script=False):
        t=zh if self.zh and zh is not None else en
        font='TI' if italic else 'CN' if self.zh and not t.isascii() else 'TB' if bold else 'T'
        width=pdfmetrics.stringWidth(t,font,size); x0=x-(width/2 if anchor=='middle' else width if anchor=='end' else 0)
        self.boxes.append({'text':t,'x0':x0,'y0':y-size*.81,'x1':x0+width,'y1':y+size*.2,'size':size,'script':script})
        self.c.setFont(font,size);self.c.setFillColor(HexColor(color))
        {'start':self.c.drawString,'middle':self.c.drawCentredString,'end':self.c.drawRightString}[anchor](x,H-y,t)
        self.svg.append(f'<text id="{self.ident("label")}" x="{x}" y="{y}" fill="{color}" font-size="{size}" font-family="Times New Roman, SimSun, serif" font-style="{'italic' if italic else 'normal'}" font-weight="{"bold" if bold else "normal"}" text-anchor="{anchor}">{escape(t)}</text>')
    def rect(self,x,y,w,h,fill='white',stroke=RULE,r=6,sw=1.5):
        c=self.c;c.setLineWidth(sw)
        if fill:c.setFillColor(HexColor(fill))
        if stroke:c.setStrokeColor(HexColor(stroke))
        c.roundRect(x,H-y-h,w,h,r,stroke=bool(stroke),fill=bool(fill))
        self.svg.append(f'<rect id="{self.ident("region")}" x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill or "none"}" stroke="{stroke or "none"}" stroke-width="{sw}"/>')
    def line(self,pts,color=GRAY,sw=1.8,dash=False,arrow=False):
        c=self.c;c.setLineWidth(sw);c.setStrokeColor(HexColor(color));c.setDash([7,5] if dash else [])
        p=c.beginPath()
        for i,(x,y) in enumerate(pts): (p.moveTo if i==0 else p.lineTo)(x,H-y)
        c.drawPath(p,stroke=1);c.setDash()
        coords=' '.join(f'{x:.3f},{y:.3f}' for x,y in pts)
        self.svg.append(f'<polyline id="{self.ident("connector")}" points="{coords}" fill="none" stroke="{color}" stroke-width="{sw}"'+(' stroke-dasharray="7 5"' if dash else '')+'/>')
        if arrow:
            self.arrows.append({'points':pts,'color':color})
            x,y=pts[-1];x0,y0=pts[-2];a=math.atan2(y-y0,x-x0)
            self.poly([(x,y),(x-9*math.cos(a)+3.5*math.sin(a),y-9*math.sin(a)-3.5*math.cos(a)),(x-9*math.cos(a)-3.5*math.sin(a),y-9*math.sin(a)+3.5*math.cos(a))],color)
    def poly(self,pts,fill,stroke=None,sw=1.5):
        p=self.c.beginPath()
        for i,(x,y) in enumerate(pts): (p.moveTo if i==0 else p.lineTo)(x,H-y)
        p.close();self.c.setFillColor(HexColor(fill));self.c.setLineWidth(sw)
        if stroke:self.c.setStrokeColor(HexColor(stroke))
        self.c.drawPath(p,fill=1,stroke=bool(stroke))
        coords=' '.join(f'{x:.3f},{y:.3f}' for x,y in pts)
        self.svg.append(f'<polygon id="{self.ident("marker")}" points="{coords}" fill="{fill}" stroke="{stroke or "none"}" stroke-width="{sw}"/>')
    def circle(self,x,y,r,fill='white',stroke=BLUE,sw=1.8):
        self.c.setLineWidth(sw)
        if fill:self.c.setFillColor(HexColor(fill))
        if stroke:self.c.setStrokeColor(HexColor(stroke))
        self.c.circle(x,H-y,r,fill=bool(fill),stroke=bool(stroke))
        self.svg.append(f'<circle id="{self.ident("node")}" cx="{x}" cy="{y}" r="{r}" fill="{fill or "none"}" stroke="{stroke or "none"}" stroke-width="{sw}"/>')
    def image(self,name,x,y,w,h):
        p=HERE/'assets'/name
        self.c.drawImage(str(p),x,H-y-h,width=w,height=h,mask='auto')
        uri='data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode()
        self.svg.append(f'<image id="{self.ident("real-data")}" x="{x}" y="{y}" width="{w}" height="{h}" preserveAspectRatio="none" xlink:href="{uri}"/>')
    def box(self,x,y,w,h,en,zh=None,fill='#F5F8FB',color=BLUE,size=30):
        self.rect(x,y,w,h,fill,color)
        self.text(x+w/2,y+h/2+size*.25,en,zh,size=size,color=color,anchor='middle')
    def header(self,x,w,en,zh,color):
        self.rect(x,8,w,52,'#F5F8FB',None,r=4)
        self.rect(x,8,5,52,color,None,r=0)
        self.text(x+18,44,en,zh,size=33,bold=True)
    def save(self):
        self.c.showPage();self.c.save();self.svg.append('</svg>')
        (self.out/(self.stem+'.svg')).write_text('\n'.join(self.svg),encoding='utf-8')
        errors=[]
        for a in self.boxes:
            if a['x0']<0 or a['x1']>W or a['y0']<0 or a['y1']>H:errors.append(['canvas',a['text']])
        for i,a in enumerate(self.boxes):
            for b in self.boxes[i+1:]:
                if min(a['x1'],b['x1'])-max(a['x0'],b['x0'])>1 and min(a['y1'],b['y1'])-max(a['y0'],b['y0'])>1:
                    errors.append(['text_overlap',a['text'],b['text']])
        metrics={'text_errors':errors,'min_font_pt':min(t['size'] for t in self.boxes if not t['script'])*SCALE,'texts':self.boxes,'source_points':P['global']['point_count'],'standalone_candidate_not_installed':True,'geometry_projections':getattr(self,'geometry',{}),'arrows':getattr(self,'arrows',[])}
        (self.out/(self.stem+'.metrics.json')).write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding='utf-8')
        print(self.stem,'errors',errors,'min_pt',metrics['min_font_pt'])

def proj(v,m,x,y,w,h):
    q=[sum((v[k]-m['center'][k])*m['basis'][k][j] for k in range(3)) for j in range(3)]
    lo,hi,bot,top=m['limits'];return x+(q[0]-lo)/(hi-lo)*w,y+(top-q[1])/(top-bot)*h


def symbol(s,x,y,base,sub=None,sup=None,size=34,color=INK,anchor='start'):
    bw=pdfmetrics.stringWidth(base,'TI',size)
    sw=max(pdfmetrics.stringWidth(sub or '','TI',size*.67),pdfmetrics.stringWidth(sup or '','T',size*.67))
    width=bw+sw
    x=x-width/2 if anchor=='middle' else x-width if anchor=='end' else x
    s.text(x,y,base,size=size,color=color,italic=True)
    if sub:s.text(x+bw,y+size*.21,sub,size=size*.67,color=color,italic=True,script=True)
    if sup:s.text(x+bw,y-size*.50,sup,size=size*.67,color=color,script=True)

def lock(s,x,y,color=GRAY):
    # Native vector lock; one legend defines parameter freezing.
    s.line([(x+4,y+10),(x+4,y+5),(x+7,y+1),(x+13,y+1),(x+16,y+5),(x+16,y+10)],color,1.8)
    s.rect(x,y+10,20,15,'white',color,2,1.5)
    s.circle(x+10,y+16,1.8,color,None)

def circle_marker(s,x,y):
    s.circle(x,y,8.5,'white',BLUE,2.3);s.circle(x,y,3,BLUE,None)

def draw(zh,out):
    s=Figure(zh,out)
    s.header(12,430,'(a) Admitted memory','(a) 已接纳记忆',PEACH)
    s.header(472,746,'(b) Candidate-local readout','(b) 候选局部读取',SAGE)
    s.header(1246,542,'(c) Same-state arbitration','(c) 同状态仲裁',LAVENDER)
    # One gutter carries the residual. Gray dashed leader means visual detail,
    # whereas solid arrows are data flow. All scene pixels remain unchanged.
    s.line([(1207,927),(1231,927),(1231,324),(1258,324)],GREEN,2.2,arrow=True)
    s.line([(443,820),(454,820),(454,861),(483,861)],BLUE,2.2,arrow=True)

    # A: two complete real frames, one compact admission module, full admitted map.
    s.text(32,96,'Earlier RGB-D views','此前的 RGB-D 观测',size=32,color=GRAY)
    for name,x in [('rgb_35.png',42),('rgb_42.png',242)]:
        s.image(name,x,112,148,148*640/360)
        s.rect(x,112,148,148*640/360,None,RULE,0,1)
    s.line([(116,376),(116,399),(222,399),(222,422)],ORANGE,1.8,arrow=True)
    s.line([(316,376),(316,399),(222,399)],ORANGE,1.8)
    s.rect(37,422,369,88,'#FFF5ED',ORANGE,6,1.5)
    s.text(221.5,456,'Nav3R',size=34,bold=True,anchor='middle',color=ORANGE)
    s.text(221.5,491,'Calibrate / check / commit','标定 / 检查 / 提交',size=30,anchor='middle',color=ORANGE)
    s.line([(222,510),(222,566)],ORANGE,1.8,arrow=True)
    s.text(252,551,'pass','通过',size=30,color=ORANGE)
    s.text(32,604,'Accepted map','已接纳地图',size=34,bold=True,color=BLUE)
    gx0,gy0,gw,gh=22,619,421,421*800/1320
    s.image('accepted_map.png',gx0,gy0,gw,gh)
    s.rect(gx0,gy0,gw,gh,None,RULE,3,1.2)
    gx,gy=proj(P['candidate_world'],P['global'],gx0,gy0,gw,gh)
    circle_marker(s,gx,gy)
    s.line([(gx-8,gy),(gx-42,gy-30)],BLUE,1.7)
    s.rect(gx-92,gy-56,49,37,'white',None,3)
    symbol(s,gx-50,gy-29,'x','i',size=34,color=BLUE,anchor='end')
    s.text(32,910,'Reject: keep map/cache','拒绝：保留地图与缓存',size=30,color=GRAY)
    s.text(32,945,'and reset the stream','并重置流状态',size=30,color=GRAY)
    # Same candidate, and exact common camera, connect map and local support.
    s.line([(gx+11,gy),(461,gy),(461,447),(488,447)],BLUE,1.3,dash=True)

    # B: real geometric support with mathematically disjoint distance shells.
    s.text(487,97,'3D support around','候选周围的三维支撑',size=31,color=GREEN)
    if not zh:symbol(s,730,97,'x','i',size=33,color=BLUE)
    else:symbol(s,808,97,'x','i',size=33,color=BLUE)
    ix,iy,iw,ih=484,112,724,724*800/1320
    s.image('local_geometry.png',ix,iy,iw,ih)
    v=P['candidate_world']
    for radius,col in [(3,VIOLET),(1.5,GREEN),(.5,ORANGE)]:
        pts=[]
        for i in range(193):
            a=i/192*math.tau
            pts.append(proj([v[0]+radius*math.cos(a),v[1],v[2]+radius*math.sin(a)],P['local'],ix,iy,iw,ih))
        s.line(pts,col,1.6)
    cx,cy=proj(v,P['local'],ix,iy,iw,ih);circle_marker(s,cx,cy)
    s.rect(cx+16,cy-25,45,39,'white',None,3)
    symbol(s,cx+21,cy+5,'x','i',size=34,color=BLUE)
    s.text(487,569,'Disjoint shells (m) / token capacity','互斥壳层（米）/ 令牌容量',size=30,color=GRAY)
    for x,label,col,fill in [(487,'[0, 0.5] / 32',ORANGE,PEACH),(731,'(0.5, 1.5] / 20',GREEN,SAGE),(975,'(1.5, 3.0] / 12',VIOLET,LAVENDER)]:
        s.rect(x,585,230,36,'white',None,0)
        s.rect(x,589,8,25,fill,None,0)
        s.text(x+16,613,label,size=30,color=col)

    # Explicit sources and ports: PTv3 supplies both Key and Value.
    # The schematic operators do not claim saved tokens or attention weights.
    s.rect(483,642,292,70,'#F7F9FA',GRAY,5)
    s.text(629,668,'Candidate state + goal','候选状态 + 目标',size=30,anchor='middle')
    s.text(629,701,'goal: "chair"','目标：“椅子”',size=30,anchor='middle',color=GRAY)
    s.rect(483,729,292,74,'#F4F8EF',GREEN,5)
    s.text(629,758,'Geometry + quality','几何 + 质量',size=31,anchor='middle',color=GREEN)
    s.text(629,791,'+ semantics*','+ 语义*',size=31,anchor='middle',color=GREEN)
    s.rect(483,828,292,66,'#F7F8FA',GRAY,5)
    lock(s,499,846)
    s.text(644,856,'Local PTv3','局部 PTv3',size=31,anchor='middle')
    s.text(644,887,'content','内容特征',size=31,anchor='middle')

    for y,ch,col in [(673,'Q',INK),(766,'K',GREEN),(861,'V',BLUE)]:
        s.line([(775,y),(812,y)],col,1.9,arrow=True)
        s.circle(835,y,23,'white',col,1.8)
        s.text(835,y+10,ch,size=34,color=col,anchor='middle',italic=True)
        s.line([(858,y),(900,y)],col,1.9,arrow=True)
    s.line([(790,861),(790,811),(835,811),(835,789)],BLUE,2.1,arrow=True)
    s.circle(790,861,2.7,BLUE,None)
    s.rect(900,642,307,241,'#F6FAF2',GREEN,6,1.6)
    s.text(1053.5,679,'Per-shell attention','逐壳层注意力',size=32,bold=True,anchor='middle',color=GREEN)
    s.line([(918,697),(1189,697)],'#CFDCC4',1)
    # Native editable mathematical typesetting, including superscript transpose.
    parts=[('softmax(QK',31,0,False),('T',21,-13,True),('/8)V',31,0,False)]
    width=sum(pdfmetrics.stringWidth(t,'T',fs) for t,fs,dy,sc in parts);xx=1053.5-width/2
    for t,fs,dy,sc in parts:
        s.text(xx,748+dy,t,size=fs,color=INK,script=sc);xx+=pdfmetrics.stringWidth(t,'T',fs)
    for j,(col,fill) in enumerate([(ORANGE,PEACH),(GREEN,SAGE),(VIOLET,LAVENDER)],1):
        x=939+(j-1)*80
        s.rect(x,775,68,55,fill,None,3)
        symbol(s,x+34,814,'u','i',str(j),size=32,color=INK,anchor='middle')
    s.text(1053.5,867,'Three shell contexts','三个壳层上下文',size=30,anchor='middle',color=GREEN)
    s.line([(1053.5,883),(1053.5,898)],GREEN,1.9,arrow=True)
    s.rect(900,899,307,58,'#EAF3E0',GREEN,5,1.6)
    s.text(922,940,'Fuse shells','壳层融合',size=32,color=GREEN)
    s.line([(1076,929),(1101,929)],GREEN,1.8,arrow=True)
    symbol(s,1115,940,'Δh','i',size=33,color=GREEN)
    s.text(483,941,'*Semantics: objects only','*语义仅用于物体候选',size=30,color=GRAY)

    # C: two shared-state, shared-weight decoder evaluations and explicit outputs.
    lock(s,1572,82);s.text(1605,105,'Frozen weights','冻结参数',size=30,color=GRAY)
    s.box(1270,132,464,65,'Shared layer-3 state','共享第3层状态',fill='#F7F8FA',color=GRAY,size=33)
    s.line([(1502,197),(1502,228),(1415,228),(1415,304)],GRAY,1.8,arrow=True)
    s.line([(1502,228),(1662,228),(1662,420)],GRAY,1.8,arrow=True)
    s.circle(1502,228,3,GRAY,None)
    s.text(1309.5,282,'Gate','门控',size=30,color=GREEN,anchor='middle')
    s.rect(1258,295,103,58,'#EAF3E0',GREEN,5)
    symbol(s,1275,335,'γ','i',size=34,color=GREEN)
    s.text(1319,335,'×',size=34,color=GREEN)
    s.line([(1361,324),(1395,324)],GREEN,2,arrow=True)
    s.circle(1415,324,20,'white',GREEN,1.9)
    s.text(1415,335,'+',size=37,color=GREEN,anchor='middle')
    s.line([(1415,344),(1415,420)],BLUE,2,arrow=True)
    s.text(1400,396,'Point path','点云分支',size=30,color=BLUE,anchor='end')
    s.text(1642,396,'Baseline','基线分支',size=30,color=GRAY,anchor='end')
    for x in [1310,1557]:
        s.rect(x,420,210,70,'#F7F8FA',GRAY,5)
        lock(s,x+12,442)
        s.text(x+121,464,'L4 + heads','L4 + 输出头',size=30,anchor='middle',color=GRAY)
    s.line([(1415,490),(1415,550)],BLUE,2,arrow=True)
    s.line([(1662,490),(1662,550)],GRAY,1.8,arrow=True)
    s.text(1538,525,'shared weights','共享权重',size=30,color=GRAY,anchor='middle')
    s.box(1305,550,220,58,'Point Ground','点云 Ground',fill='#F1F7FA',color=BLUE,size=31)
    s.box(1547,550,220,58,'Frozen Ground','冻结 Ground',fill='#F7F8FA',color=GRAY,size=31)
    s.line([(1415,608),(1415,657)],BLUE,1.9,arrow=True)
    s.line([(1662,608),(1662,657)],GRAY,1.9,arrow=True)
    symbol(s,1431,642,'A','t',size=30,color=BLUE)
    s.text(1465,642,'= 1',size=30,color=BLUE)
    symbol(s,1567,642,'A','t',size=30,color=GRAY)
    s.text(1601,642,'= 0',size=30,color=GRAY)
    s.rect(1339,657,399,90,'#F0EFF9',VIOLET,5,1.7)
    s.text(1538.5,693,'Same-state arbiter','同状态仲裁器',size=33,anchor='middle',color=VIOLET)
    symbol(s,1388,731,'A','t',size=30,color=VIOLET)
    s.text(1422,731,'= 0: frozen Ground','= 0：冻结 Ground',size=30,color=VIOLET)
    s.line([(1538.5,747),(1538.5,801)],VIOLET,2,arrow=True)
    s.box(1350,801,370,65,'Ground output','Ground 输出',fill='#F5F3FA',color=VIOLET,size=34)
    # Published Decision always comes directly from the baseline decoder.
    s.line([(1767,455),(1780,455),(1780,925),(1756,925)],GRAY,1.9,arrow=True)
    s.box(1300,899,456,51,'Decision = frozen output','Decision = 冻结输出',fill='#F7F8FA',color=GRAY,size=32)
    # No observed-action result is implied by the colored architecture arrows.
    s.geometry={'global':{'box':[gx0,gy0,gw,gh],'candidate_pixel':[gx,gy]},
                'local':{'box':[ix,iy,iw,ih],'candidate_pixel':[cx,cy]},
                'radii':[.5,1.5,3.0],'shell_intervals':[[0,.5],[.5,1.5],[1.5,3.]],
                'capacities':[32,20,12],'same_case_and_camera':True}
    s.save()

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--round',default='round_01');a=ap.parse_args()
    out=HERE/a.round;out.mkdir(exist_ok=True)
    for zh in [False,True]:draw(zh,out)
