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
W,H=1800,834
SCALE=504/W
INK='#253341'; GRAY='#69737C'; RULE='#CFD8DF'; BLUE='#276C94'
ORANGE='#A3663D'; GREEN='#5B8241'; VIOLET='#7574AF'
PEACH='#EFAC7E'; SAGE='#A9CF89'; LAVENDER='#ABADE5'
for name,file in [('T','times.ttf'),('TB','timesbd.ttf'),('CN','simsun.ttc')]:
    pdfmetrics.registerFont(TTFont(name,'C:/Windows/Fonts/'+file,subfontIndex=0))
P=json.loads((HERE/'provenance.json').read_text())

class Figure:
    def __init__(self,zh,out):
        self.zh=zh; self.out=out; self.boxes=[]; self.n=0
        self.stem='nav3r_fig3_densecase_'+('zh' if zh else 'en')
        self.c=canvas.Canvas(str(out/(self.stem+'.pdf')),pagesize=(504,H*SCALE),initialFontName='T',initialFontSize=9)
        self.c.setTitle('Nav3R Figure 3 candidate: real ObjectNav memory and local evidence')
        self.c.setAuthor('Nav3R authors');self.c.scale(SCALE,SCALE)
        self.svg=[f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
                  '<title>Nav3R: real ObjectNav geometry, local readout, and same-state arbitration</title>',
                  '<desc>Real replay observations and reconstructed geometry; editable labels and mechanism. Object candidate #24 comes from the recorded candidate set at action step 43 in scene mL8ThkuaVTM. It illustrates local readout and is not the selected action waypoint. Rings are horizontal sections of spherical neighborhoods, not attention weights. The recorded early guard retains frozen Ground at this step.</desc>']
    def ident(self,prefix): self.n+=1;return f'{prefix}-{self.n}'
    def text(self,x,y,en,zh=None,size=30,color=INK,bold=False,anchor='start'):
        t=zh if self.zh and zh is not None else en
        font='CN' if self.zh and not t.isascii() else 'TB' if bold else 'T'
        width=pdfmetrics.stringWidth(t,font,size); x0=x-(width/2 if anchor=='middle' else width if anchor=='end' else 0)
        self.boxes.append({'text':t,'x0':x0,'y0':y-size*.81,'x1':x0+width,'y1':y+size*.2,'size':size})
        self.c.setFont(font,size);self.c.setFillColor(HexColor(color))
        {'start':self.c.drawString,'middle':self.c.drawCentredString,'end':self.c.drawRightString}[anchor](x,H-y,t)
        self.svg.append(f'<text id="{self.ident("label")}" x="{x}" y="{y}" fill="{color}" font-size="{size}" font-family="Times New Roman, SimSun, serif" font-weight="{"bold" if bold else "normal"}" text-anchor="{anchor}">{escape(t)}</text>')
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
        metrics={'text_errors':errors,'min_font_pt':min(t['size'] for t in self.boxes)*SCALE,'texts':self.boxes,'source_points':P['global']['point_count'],'standalone_candidate_not_installed':True}
        (self.out/(self.stem+'.metrics.json')).write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding='utf-8')
        print(self.stem,'errors',errors,'min_pt',metrics['min_font_pt'])

def proj(v,m,x,y,w,h):
    q=[sum((v[k]-m['center'][k])*m['basis'][k][j] for k in range(3)) for j in range(3)]
    lo,hi,bot,top=m['limits'];return x+(q[0]-lo)/(hi-lo)*w,y+(top-q[1])/(top-bot)*h

def draw(zh,out):
    s=Figure(zh,out)
    s.header(12,540,'(a) Admit metric memory','(a) 接纳度量记忆',PEACH)
    s.header(582,638,'(b) Read local 3D evidence','(b) 读取局部三维证据',SAGE)
    s.header(1250,538,'(c) Arbitrate at the same state','(c) 在相同状态下仲裁',LAVENDER)
    s.line([(565,82),(565,806)],RULE,1)
    s.line([(1235,82),(1235,806)],RULE,1)
    # All cross-panel connections are drawn before insets and labels.
    s.line([(535,586),(574,586),(574,117),(600,117)],BLUE,2.1,arrow=True)
    s.line([(1204,735),(1227,735),(1227,325),(1272,325)],BLUE,2.1,arrow=True)
    # Two real observations preceding the displayed map; neither is from its future.
    s.text(32,99,'RGB-D stream: goal "chair"','RGB-D 观测流：目标“椅子”',size=29)
    s.image('rgb_35.png',33,117,133,133*640/360)
    s.image('rgb_42.png',193,117,133,133*640/360)
    s.rect(33,117,133,133*640/360,None,RULE,0,1)
    s.rect(193,117,133,133*640/360,None,RULE,0,1)
    s.text(99,388,'step 35','第35步',size=29,anchor='middle',color=GRAY)
    s.text(259,388,'step 42','第42步',size=29,anchor='middle',color=GRAY)
    s.line([(326,233),(345,233),(345,142),(360,142)],BLUE,arrow=True)
    s.box(360,117,189,50,'Nav3R',size=29)
    s.line([(455,167),(455,206)],BLUE,arrow=True)
    s.box(374,206,164,62,'Calibrate','度量标定',fill='#FFF5ED',color=ORANGE,size=29)
    s.line([(456,268),(456,296)],ORANGE,arrow=True)
    s.box(374,296,164,62,'Admit','接纳检查',fill='#FFF5ED',color=ORANGE,size=29)
    s.line([(456,358),(456,418)],GREEN,2,arrow=True)
    s.text(497,397,'pass','通过',size=29,color=GREEN,anchor='middle')
    s.text(30,451,'Accepted map, step 42','已接纳地图，第42步',size=32,bold=True,color=BLUE)
    s.image('accepted_map.png',24,467,524,524*800/1320)
    gx,gy=proj(P['candidate_world'],P['global'],24,467,524,524*800/1320)
    s.circle(gx,gy,8,'white',BLUE,2.5);s.circle(gx,gy,2.8,BLUE,None)
    s.line([(gx-8,gy),(gx-42,gy-34)],BLUE,1.7)
    s.rect(gx-91,gy-60,45,35,'white',None,3)
    s.text(gx-51,gy-33,'24',size=29,color=BLUE,anchor='end')
    s.text(30,813,'Reject: keep map/cache; reset stream','拒绝：保留地图/缓存，重置流状态',size=29,color=GRAY)
    # (b) Real cloud and recorded candidate in the same world coordinate frame.
    s.box(600,89,602,56,'Frozen PTv3 encodes accepted geometry','冻结 PTv3 编码已接纳几何',size=30)
    s.line([(900,145),(900,210)],BLUE,1.8,arrow=True)
    s.text(600,189,'Candidate #24','候选项 #24',size=31,bold=True,color=BLUE)
    s.text(1202,189,'recorded at step 43','记录于第43步',size=29,anchor='end',color=GRAY)
    ix,iy,iw,ih=600,211,602,602*800/1320
    s.image('local_geometry.png',ix,iy,iw,ih)
    for radius,col in [(3,VIOLET),(1.5,GREEN),(.5,ORANGE)]:
        v=P['candidate_world'];pts=[]
        for i in range(145):
            a=i/144*math.tau;pts.append(proj([v[0]+radius*math.cos(a),v[1],v[2]+radius*math.sin(a)],P['local'],ix,iy,iw,ih))
        s.line(pts,col,2.1)
    cx,cy=proj(P['candidate_world'],P['local'],ix,iy,iw,ih)
    s.circle(cx,cy,8,'white',BLUE,2.5);s.circle(cx,cy,2.8,BLUE,None)
    # Labels state design capacities, never pretend to be measured attention.
    s.text(600,602,'3D radius / token capacity','三维半径 / 令牌容量',size=29,color=GRAY)
    for x,r,n,col,fill in [(610,'0.5',32,ORANGE,PEACH),(818,'1.5',20,GREEN,SAGE),(1026,'3.0',12,VIOLET,LAVENDER)]:
        for k in range(3):s.rect(x+k*7,624+k*3,12,27,fill,col,r=0,sw=.8)
        s.text(x+39,651,f'{r} m / {n}',size=29,color=col)
    s.rect(600,676,602,111,'#F3F8FA',BLUE,6,1.4)
    s.text(618,705,'Query: candidate state + goal','查询：候选状态 + 目标',size=29)
    s.text(618,741,'Keys: geometry + quality + semantics*','键：几何 + 质量 + 语义*',size=29)
    s.text(618,776,'Values: PTv3 content only','值：仅 PTv3 内容',size=30,color=BLUE)
    s.text(600,813,'*Object candidates only','*语义仅用于物体候选项',size=29,color=GRAY)
    # (c) General interface; recorded early guard status is stated explicitly.
    s.line([(1510,148),(1510,196)],GRAY,arrow=True)
    s.line([(1510,254),(1510,303)],GRAY,arrow=True)
    s.line([(1436,325),(1488,325)],BLUE,2.2,arrow=True)
    s.line([(1510,347),(1510,397)],BLUE,2.2,arrow=True)
    s.line([(1510,455),(1510,520)],BLUE,2.2,arrow=True)
    s.line([(1510,582),(1510,633)],BLUE,2.2,arrow=True)
    # Baseline bypass ends at arbiter, independent of point branch.
    s.line([(1736,118),(1771,118),(1771,551),(1735,551)],GRAY,1.8,dash=True,arrow=True)
    s.box(1274,89,462,59,'Frozen policy: shared state','冻结策略：共享状态',color=GRAY,fill='#F7F8FA')
    s.box(1345,196,330,58,'Layer 3 candidates','第3层候选状态',color=GRAY,fill='#F7F8FA')
    s.box(1272,284,164,82,'','',size=30)
    s.text(1354,318,'Gated','门控',size=29,color=BLUE,anchor='middle')
    s.text(1354,351,'residual','残差',size=29,color=BLUE,anchor='middle')
    s.circle(1510,325,22,'white',BLUE,2)
    s.text(1510,334,'+',size=37,color=BLUE,anchor='middle')
    s.box(1328,397,360,58,'Frozen layer 4 + heads','冻结第4层 + 输出头',color=GRAY,fill='#F7F8FA')
    s.text(1529,493,'Point Ground','点云 Ground',size=29,color=BLUE)
    s.text(1739,284,'Frozen Ground','冻结 Ground',size=29,color=GRAY,anchor='end')
    s.box(1280,520,455,62,'Fixed same-state arbiter','固定的同状态仲裁器',fill='#FFF5ED',color=ORANGE)
    s.box(1300,633,411,61,'Ground: point or frozen','Ground：点云或冻结',size=31)
    s.text(1280,730,'Decision always remains frozen','Decision 始终使用冻结输出',size=29,color=GRAY)
    s.rect(1274,756,461,52,'#EEF6FA',None,6)
    s.text(1291,790,'Step 43: early guard active','第43步：早期保护生效',size=29,color=BLUE)
    # Scene identifier and display/replay distinctions belong in the caption.
    s.save()

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--round',default='round_01');a=ap.parse_args()
    out=HERE/a.round;out.mkdir(exist_ok=True)
    for zh in [False,True]:draw(zh,out)
