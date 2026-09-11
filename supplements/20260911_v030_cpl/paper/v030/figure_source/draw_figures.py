"""Editable figures for Nav3R v030; preserve the approved hybrid real-case Figure 3.

Run with the bundled Python (reportlab). SVG and PDF share one scene graph;
PDF embeds Times New Roman / SimSun, and SVG retains semantic live text.
All plot values are loaded from archived evidence, never typed as measurements.
"""
from pathlib import Path
from xml.sax.saxutils import escape
import argparse, json, math, random, shutil
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor

HERE = Path(__file__).resolve().parent
EN = HERE.parent
ZH = EN.parent / 'v030_zh_literal_review'
for name, file in [('T','times.ttf'),('TB','timesbd.ttf'),('CN','simsun.ttc')]:
    pdfmetrics.registerFont(TTFont(name, 'C:/Windows/Fonts/'+file, subfontIndex=0))
INK='#253341'; GRAY='#69737C'; RULE='#C7D0D9'; BLUE='#276C94'
PALE='#F1F7FA'; GREEN='#4E7838'; ORANGE='#99603A'; RED='#A34B50'
WHITE='#FFFFFF'; VIOLET='#62649B'
PEACH='#EFAC7E'; SAGE='#A9CF89'; LAVENDER='#ABADE5'

class Scene:
    def __init__(self,name,w,h,zh=False,title=''):
        self.name,self.w,self.h,self.zh=name,w,h,zh
        self.items=[]; self.n=0; self.title=title; self.measurements=[]
    def choose(self,a,b): return b if self.zh else a
    def add(self,tag,ident,**kw):
        self.n+=1; self.items.append((tag,ident or f'{tag}-{self.n}',kw))
    def rect(self,x,y,w,h,fill=WHITE,stroke=RULE,r=0,sw=1.5,id=None):
        self.add('rect',id,x=x,y=y,w=w,h=h,fill=fill,stroke=stroke,r=r,sw=sw)
    def circle(self,x,y,r,fill=WHITE,stroke=None,sw=1.5,id=None):
        self.add('circle',id,x=x,y=y,r=r,fill=fill,stroke=stroke,sw=sw)
    def line(self,points,color=GRAY,sw=1.7,dash=False,arrow=False,id=None):
        self.add('line',id,points=points,color=color,sw=sw,dash=dash,arrow=arrow)
    def poly(self,points,fill,stroke=None,sw=1.5,id=None):
        self.add('poly',id,points=points,fill=fill,stroke=stroke,sw=sw)
    def text(self,x,y,en,zh=None,size=24,color=INK,bold=False,anchor='start',id=None):
        s=self.choose(en,zh if zh is not None else en)
        for i,t in enumerate(s.split('\n')):
            latin=getattr(self,'latin_font_fallback',False) and t.isascii()
            font='CN' if self.zh and not latin else ('TB' if bold else 'T')
            width=pdfmetrics.stringWidth(t,font,size)
            x0=x-(width/2 if anchor=='middle' else width if anchor=='end' else 0)
            self.measurements.append(dict(text=t,x0=x0,y0=y+i*(size+6)-size*.8,
                                          x1=x0+width,y1=y+i*(size+6)+size*.22,font=size))
            self.add('text',f'{id}-{i}' if id else None,x=x,y=y+i*(size+6),s=t,
                     size=size,color=color,bold=bold,anchor=anchor,font=font)
    def box(self,x,y,w,h,en,zh=None,fill=PALE,color=BLUE,size=24,id=None):
        t=self.choose(en,zh if zh is not None else en)
        count=len(t.split('\n'))
        if count>1:y-=4;h+=8
        self.rect(x,y,w,h,fill,color,r=8,id=id)
        base=y+h/2-(count-1)*(size+6)/2+size*.23
        self.text(x+w/2,base,en,zh,size=size,anchor='middle',color=color,id=(id+'-label') if id else None)
    def panel(self,x,y,w,h,en,zh):
        self.rect(x,y,w,h,WHITE,RULE,r=10)
        self.items.insert(0,self.items.pop())  # panel fills never erase cross-panel edges
        self.text(x+18,y+32,en,zh,bold=True,size=27)
    def tokens(self,x,y,color,count=4):
        for i in range(count): self.rect(x+i*10,y+i*3,8,36,color,None)
    def cloud(self,x,y,w,h,stage=2):
        """Schematic incremental room, not an experimental reconstruction."""
        rng=random.Random(19)
        for i in range(95):
            u=rng.random(); v=rng.random()
            if i % 3==0: px=x+w*(.12+.70*u); py=y+h*(.70+.22*v)
            elif i % 3==1: px=x+w*(.10+.10*v); py=y+h*(.12+.66*u)
            else: px=x+w*(.17+.72*u); py=y+h*(.12+.10*v)
            region=0 if px<x+w*.38 else 1 if px<x+w*.63 else 2
            if region<=stage: self.circle(px,py,2.0,[ORANGE,GREEN,VIOLET][region])
    def save(self,outdir):
        outdir.mkdir(exist_ok=True,parents=True)
        family="Times New Roman, SimSun, serif" if self.zh else "Times New Roman, Times, serif"
        xml=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" viewBox="0 0 {self.w} {self.h}">',
             f'<title>{escape(self.title)}</title>',
             '<desc>Native vector artwork. Editable text and named primitive shapes. All scene sketches are schematic.</desc>',
             f'<style>text{{font-family:{family}}}</style>',
             '<defs><marker id="arrow" markerWidth="6.4" markerHeight="4.8" refX="6.1" refY="2.4" orient="auto" markerUnits="userSpaceOnUse"><path d="M0 0 L6.4 2.4 L0 4.8 Z" fill="#69737C"/></marker></defs>']
        scale=(504 if self.w>1000 else 244)/self.w
        c=canvas.Canvas(str(outdir/(self.name+'.pdf')),pagesize=(self.w*scale,self.h*scale),pageCompression=1,
                        initialFontName='CN' if self.zh else 'T',initialFontSize=24,initialLeading=30)
        c.setTitle(self.title); c.setAuthor('Nav3R authors'); c.scale(scale,scale)
        def style(d):
            c.setLineWidth(d.get('sw',1.5)); c.setDash()
            if d.get('fill'):c.setFillColor(HexColor(d['fill']))
            if d.get('stroke'):c.setStrokeColor(HexColor(d['stroke']))
        def paint(d):return int(bool(d.get('stroke'))),int(bool(d.get('fill')))
        for tag,id,d in self.items:
            if tag=='text':
                xml.append(f'<text id="{id}" x="{d["x"]}" y="{d["y"]}" font-size="{d["size"]}" font-weight="{"bold" if d["bold"] else "normal"}" fill="{d["color"]}" text-anchor="{d["anchor"]}">{escape(d["s"])}</text>')
                c.setFont(d['font'],d['size']);c.setFillColor(HexColor(d['color']))
                fn={'start':c.drawString,'middle':c.drawCentredString,'end':c.drawRightString}[d['anchor']]
                fn(d['x'],self.h-d['y'],d['s'])
            elif tag=='rect':
                xml.append(f'<rect id="{id}" x="{d["x"]}" y="{d["y"]}" width="{d["w"]}" height="{d["h"]}" rx="{d["r"]}" fill="{d["fill"] or "none"}" stroke="{d["stroke"] or "none"}" stroke-width="{d["sw"]}"/>')
                style(d);st,fi=paint(d);c.roundRect(d['x'],self.h-d['y']-d['h'],d['w'],d['h'],d['r'],stroke=st,fill=fi)
            elif tag=='circle':
                xml.append(f'<circle id="{id}" cx="{d["x"]}" cy="{d["y"]}" r="{d["r"]}" fill="{d["fill"] or "none"}" stroke="{d["stroke"] or "none"}" stroke-width="{d["sw"]}"/>')
                style(d);st,fi=paint(d);c.circle(d['x'],self.h-d['y'],d['r'],stroke=st,fill=fi)
            elif tag=='poly':
                coords=' '.join(f'{x},{y}' for x,y in d['points'])
                xml.append(f'<polygon id="{id}" points="{coords}" fill="{d["fill"] or "none"}" stroke="{d["stroke"] or "none"}" stroke-width="{d["sw"]}"/>')
                style(d);p=c.beginPath()
                for i,(x,y) in enumerate(d['points']): (p.moveTo if i==0 else p.lineTo)(x,self.h-y)
                p.close();st,fi=paint(d);c.drawPath(p,stroke=st,fill=fi)
            elif tag=='line':
                coords=' '.join(f'{x},{y}' for x,y in d['points'])
                dashed=' stroke-dasharray="7 5"' if d['dash'] else ''
                marker=' marker-end="url(#arrow)"' if d['arrow'] else ''
                xml.append(f'<polyline id="{id}" points="{coords}" fill="none" stroke="{d["color"]}" stroke-width="{d["sw"]}"{dashed}{marker}/>')
                c.setStrokeColor(HexColor(d['color']));c.setLineWidth(d['sw']);c.setDash([7,5] if d['dash'] else [])
                p=c.beginPath()
                for i,(x,y) in enumerate(d['points']): (p.moveTo if i==0 else p.lineTo)(x,self.h-y)
                c.drawPath(p,stroke=1,fill=0);c.setDash()
                if d['arrow']:
                    x,y=d['points'][-1]; x0,y0=d['points'][-2];a=math.atan2(y-y0,x-x0)
                    pts=[(x,y),(x-6.4*math.cos(a)+2.4*math.sin(a),y-6.4*math.sin(a)-2.4*math.cos(a)),(x-6.4*math.cos(a)-2.4*math.sin(a),y-6.4*math.sin(a)+2.4*math.cos(a))]
                    p=c.beginPath()
                    for i,(xx,yy) in enumerate(pts): (p.moveTo if i==0 else p.lineTo)(xx,self.h-yy)
                    p.close();c.setFillColor(HexColor(GRAY));c.drawPath(p,stroke=0,fill=1)
        xml.append('</svg>');(outdir/(self.name+'.svg')).write_text('\n'.join(xml),encoding='utf-8')
        c.showPage();c.save()
        errors=[]
        for m in self.measurements:
            if m['x0']<0 or m['y0']<0 or m['x1']>self.w or m['y1']>self.h:errors.append(['canvas',m])
        for i,a in enumerate(self.measurements):
            for b in self.measurements[i+1:]:
                if min(a['x1'],b['x1'])>max(a['x0'],b['x0'])+1 and min(a['y1'],b['y1'])>max(a['y0'],b['y0'])+1:errors.append(['text_overlap',a['text'],b['text']])
        (outdir/(self.name+'.metrics.json')).write_text(json.dumps(dict(errors=errors,min_font_pt=min(m['font'] for m in self.measurements)*scale,texts=self.measurements),ensure_ascii=False,indent=2),encoding='utf-8')
        print(self.name, 'ZH' if self.zh else 'EN', 'measurement errors:',errors)

def tile_stack(s,x,y,color,n=3):
    for j in range(n):
        s.rect(x+j*9,y+j*5,23,62,WHITE,RULE,sw=1)
        for k in range(3): s.rect(x+j*9+3,y+j*5+3+k*19,17,16,color,None)

def header(s,x,w,title,zh,color):
    s.rect(x,4,w,49,'#F5F8FD',None,r=4)
    s.rect(x,4,5,49,color,None)
    s.text(x+16,35,title,zh,size=28,bold=True)

def navigation(zh):
    s=Scene('navigation_interface',1500,595,zh,'Nav3R: admitted geometry, local evidence, and same-state arbitration')
    header(s,5,436,'(a) Admit persistent geometry','(a) 接纳持久几何',PEACH)
    header(s,466,463,'(b) Read candidate-local evidence','(b) 读取候选项局部证据',SAGE)
    header(s,954,540,'(c) Arbitrate at the same state','(c) 在相同状态下仲裁',LAVENDER)
    s.line([(453,65),(453,527)],RULE,1)
    s.line([(941,65),(941,527)],RULE,1)
    # The update gate separates commit from a terminal preserve/reset branch.
    s.text(25,89,'Streaming point-map proposal','流式点图提议',size=25,bold=True)
    s.cloud(25,105,136,82)
    s.line([(165,146),(194,146)],arrow=True)
    s.box(194,115,233,64,'Depth calibration\n+ sensor pose','深度标定 +\n传感器位姿',size=24,fill='#FFF6E9',color=ORANGE,id='metric-world-transform')
    s.line([(310,179),(310,219)],arrow=True)
    s.box(36,219,391,54,'Depth consistency + translation','深度一致性 + 平移条件',size=25,fill='#FFF6E9',color=ORANGE,id='transactional-admission')
    s.line([(133,273),(133,327)],GREEN,arrow=True,id='accept-commit')
    s.text(55,307,'accept','接纳',size=24,color=GREEN)
    s.line([(332,273),(332,327)],GRAY,dash=True,arrow=True,id='reject-preserve-terminal')
    s.text(316,307,'quality fail','质量失败',size=24,color=GRAY,anchor='end')
    s.rect(28,327,203,104,PALE,BLUE,r=6)
    s.cloud(35,332,185,90)
    s.text(130,461,'Accepted metric map','已接纳的度量地图',size=25,color=BLUE,anchor='middle')
    s.box(256,327,177,88,'Keep map/cache\nReset stream','保留地图/缓存\n重置流状态',size=24,fill='#F7F8F9',color=GRAY,id='rejected-update-state')
    s.text(28,494,'Quality-pass rotation: advance stream;','质量通过的旋转：推进观测流；',size=24,color=GRAY)
    s.text(28,525,'keep map/cache (no commit)','保留地图/缓存（不提交）',size=24,color=GRAY)
    # Encode only accepted geometry; the elbow occupies the inter-panel gutter.
    s.line([(231,385),(243,385),(243,437),(446,437),(446,112),(485,112)],BLUE,arrow=True,id='accepted-map-to-ptv3')
    s.box(485,83,425,58,'Frozen PTv3 point features','冻结 PTv3 点特征',size=26,fill='#F5F8FD',color=BLUE,id='frozen-ptv3')
    s.line([(583,141),(583,169)],BLUE,arrow=True)
    cx,cy=583,275
    for radius,fill in [(99,'#ECECF8'),(49.5,'#E7F1DE'),(16.5,'#FBE4D3')]:
        s.circle(cx,cy,radius,fill,RULE,1.4)
    rng=random.Random(26)
    for j in range(68):
        a=rng.random()*math.tau;r=math.sqrt(rng.random())*95
        s.circle(cx+r*math.cos(a),cy+r*math.sin(a),1.7,GRAY)
    s.poly([(cx,cy-10),(cx-8,cy+8),(cx+8,cy+8)],BLUE)
    s.text(486,398,'Candidate center','候选项中心',size=24,color=BLUE)
    for y,r,color,label in [(205,99,LAVENDER,'3.0 m / 12'),(271,49.5,SAGE,'1.5 m / 20'),(337,16.5,PEACH,'0.5 m / 32')]:
        sx=cx+r*.71;sy=cy-r*.70
        s.line([(sx,sy),(707,y-9)],GRAY,1.1)
        s.rect(718,y-24,15,21,color,None)
        s.text(743,y,label,size=24)
    s.text(712,378,'Radius / capacity','半径 / 容量',size=24,color=GRAY)
    s.rect(480,419,435,108,PALE,BLUE,r=6,id='local-attention')
    s.text(498,447,'Query: candidate + goal','查询：候选项 + 目标',size=24)
    s.text(498,479,'Keys: + geometry, quality, semantics*','键：加入几何、质量、语义*',size=24)
    s.text(498,510,'Values: PTv3 content only','值：仅 PTv3 内容',size=24,color=BLUE)
    # A separate frozen branch and a point-informed branch meet at arbitration.
    s.box(978,81,490,57,'Frozen policy: shared observation / state','冻结策略：共用观测 / 状态',size=25,fill='#F7F8F9',color=GRAY,id='same-policy-state')
    s.line([(1220,138),(1220,170)],arrow=True)
    s.box(1093,170,254,48,'Layer 3 candidates','第 3 层候选项',size=25,fill='#F7F8F9',color=GRAY,id='frozen-layer3')
    tile_stack(s,984,163,LAVENDER)
    s.text(976,265,'Local read','局部读取',size=24,color=BLUE)
    s.line([(915,470),(934,470),(934,298),(974,298)],BLUE,arrow=True,id='read-to-residual')
    s.box(974,276,179,45,'3D residual','三维残差',size=25,id='rank8-residual')
    s.line([(1153,298),(1198,298)],BLUE,arrow=True)
    s.line([(1220,218),(1220,276)],arrow=True)
    s.circle(1220,298,22,WHITE,BLUE,1.8)
    s.line([(1211,298),(1229,298)],BLUE);s.line([(1220,289),(1220,307)],BLUE)
    s.line([(1220,320),(1220,354)],arrow=True)
    s.box(1071,354,298,52,'Frozen layer 4 + heads','冻结第 4 层 + 预测头',size=25,fill='#F7F8F9',color=GRAY,id='frozen-heads')
    s.line([(1220,406),(1220,450)],arrow=True)
    s.text(1232,435,'Point logits','点云 logits',size=24,color=BLUE)
    s.box(1047,450,364,55,'Fixed same-state arbiter','固定的同状态仲裁器',size=25,fill='#FFF6E9',color=ORANGE,id='same-state-arbiter')
    s.line([(1468,109),(1480,109),(1480,477),(1411,477)],GRAY,dash=True,arrow=True,id='frozen-logit-bypass')
    s.text(1460,239,'Frozen logits','冻结 logits',size=24,color=GRAY,anchor='end')
    # Shared bottom lane adopts Fig. 2's blue conditioning-lane vocabulary.
    s.rect(5,547,1489,43,PALE,'#8EAFC3',r=5,sw=1)
    s.text(22,576,'Memory interface','记忆接口',size=24,color=BLUE,bold=True)
    s.text(258,576,'*Semantics: objects only','*语义：仅对象候选项',size=24,color=GRAY)
    s.text(716,576,'Ground: point or frozen; Decision: always frozen','Ground：点云或冻结分支；Decision：始终冻结',size=24,color=BLUE)
    return s

def mechanism(zh):
    s=Scene('mechanism_comparison',1500,588,zh,'Controlled memory interventions on 66 paired episodes')
    s.latin_font_fallback=True  # Match Latin labels and numeric columns in both languages.
    facts=json.loads((EN/'results.facts.json').read_text(encoding='utf-8'))
    section=next(v for v in facts.values() if isinstance(v,dict) and 'conditions_percent_except_dtg_m' in v)
    d=section['conditions_percent_except_dtg_m']
    # Rows are grouped by intervention purpose, never ranked by outcome.
    groups=[('Reference systems','参考系统',PALE,BLUE,[
        ('baseline','Frozen MTU3D baseline','冻结 MTU3D 基线'),
        ('raw_rgbd','Raw RGB-D accumulation','原始 RGB-D 累积'),
        ('correct','Correct reconstruction','正确重建')]),
      ('Geometry / content','几何 / 内容','#FFF4E9',ORANGE,[
        ('coordinate','Coordinate corruption','坐标破坏'),('ptv3_zero','PTv3-zero','PTv3-zero')]),
      ('Object semantics','对象语义','#EFF6E9',GREEN,[
        ('semantic_zero','Semantic zero','语义置零'),('semantic_shuffle','Semantic shuffle','语义打乱')]),
      ('Current-scene evidence','当前场景证据','#F1F0FA',VIOLET,[
        ('wrong_scene_1','Wrong scene 1','错误场景 1'),('wrong_scene_2','Wrong scene 2','错误场景 2'),
        ('wrong_scene_3','Wrong scene 3','错误场景 3'),('wrong_scene_mean','Three-replica mean','三个复本均值')])]
    cols=[('sr_025','StopSR (%)',(30,50),[30,40,50]),('spl_025','StopSPL (%)',(8,13),[8,10,12]),('softspl','SoftSPL (%)',(12,17),[12,14,16]),('final_dtg_m','DTG (m)',(3,4),[3,3.5,4])]
    xs=[520,765,1010,1255];pw=155
    s.text(18,34,'Memory interventions','记忆干预',size=27,bold=True)
    s.text(18,66,'66 episodes / 36 scenes','66 回合 / 36 场景',size=24,color=GRAY)
    # The baseline guides are common across groups, each metric has its own units.
    for a,(metric,title,lim,ticks) in enumerate(cols):
        x=xs[a]
        s.line([(x-18,77),(x+pw+67,77)],RULE,sw=1)
        s.text(x+pw/2+7,34,f'({chr(97+a)}) '+title,size=25,bold=True,anchor='middle')
        s.text(x+pw/2+7,64,'0.25 m; higher' if a<2 else ('lower is better' if a==3 else 'higher is better'),'0.25 m；越高越好' if a<2 else ('越低越好' if a==3 else '越高越好'),size=24,color=GRAY,anchor='middle')
        for t in ticks:
            px=x+(t-lim[0])/(lim[1]-lim[0])*pw
            s.line([(px,83),(px,522)],'#E1E6EB',sw=.8,id=f'grid-{metric}-{t}')
            s.text(px,548,f'{t:g}',size=24,color=GRAY,anchor='middle')
        bx=x+(d['baseline'][metric]-lim[0])/(lim[1]-lim[0])*pw
        s.line([(bx,83),(bx,522)],GRAY,sw=1.2,dash=True,id='baseline-guide-'+metric)
    y=98; row=36;seen=[]
    for gi,(en,cn,fill,color,rows) in enumerate(groups):
        height=len(rows)*row
        s.rect(5,y-19,161,height+6,fill,None,r=4,id=f'group-background-{gi}')
        s.rect(5,y-19,4,height+6,color,None,id=f'group-accent-{gi}')
        if gi: s.line([(181,y-24),(1492,y-24)],RULE,sw=.8)
        # Group name is separate from row labels, allowing generous readable text.
        group_en={'Reference systems':'Reference\nsystems','Geometry / content':'Geometry /\ncontent','Object semantics':'Object\nsemantics','Current-scene evidence':'Current-scene\nevidence'}[en]
        group_cn={'参考系统':'参考\n系统','几何 / 内容':'几何 /\n内容','对象语义':'对象\n语义','当前场景证据':'当前场景\n证据'}[cn]
        s.text(17,y+height/2-26,group_en,group_cn,size=24,color=color,bold=True)
        for key,label,clabel in rows:
            seen.append(key)
            c=BLUE if key=='correct' else (GRAY if gi==0 else color)
            if key=='correct': s.rect(178,y-18,1314,40,'#EEF6FA',None,r=3,id='correct-row-background')
            if key=='wrong_scene_mean':s.line([(183,y-17),(1492,y-17)],RULE,sw=1)
            s.text(184,y+8,label,clabel,size=24,color=BLUE if key=='correct' else INK,bold=key=='correct',id='condition-'+key)
            for a,(metric,title,lim,ticks) in enumerate(cols):
                x=xs[a];v=d[key][metric];px=x+(v-lim[0])/(lim[1]-lim[0])*pw
                ident=f'point-{key}-{metric}'
                if key=='correct': s.poly([(px,y-7),(px+7,y),(px,y+7),(px-7,y)],BLUE,BLUE,sw=1.2,id=ident)
                elif key=='baseline': s.rect(px-4.7,y-4.7,9.4,9.4,GRAY,None,id=ident)
                else: s.circle(px,y,5.2 if key=='wrong_scene_mean' else 4.7,WHITE if key=='wrong_scene_mean' else c,c,1.8,id=ident)
                s.text(x+pw+68,y+8,f'{v:.3f}' if a==3 else f'{v:.2f}',size=24,color=BLUE if key=='correct' else INK,bold=key=='correct',anchor='end',id=f'value-{key}-{metric}')
            y+=row
        y+=12
    assert set(seen)==set(d)
    s.poly([(23,566),(30,573),(23,580),(16,573)],BLUE,BLUE,sw=1.2,id='legend-correct')
    s.text(43,581,'Correct reconstruction','正确重建',size=24,color=BLUE)
    s.rect(524,568.3,9.4,9.4,GRAY,None,id='point-legend-baseline')
    s.line([(547,573),(586,573)],GRAY,sw=1.2,dash=True,id='legend-baseline-guide')
    s.text(602,581,'Frozen baseline','冻结基线',size=24,color=GRAY)
    s.circle(1037,573,5.2,WHITE,VIOLET,1.8,id='legend-replica-mean')
    s.text(1058,581,'Three-replica mean','三个复本均值',size=24,color=VIOLET)
    # SVG and PDF use the same explicit paint order: backgrounds, guides,
    # then all labels/markers. A row highlight can never erase a guide.
    def layer(item):
        tag,ident,_=item
        if tag=='rect' and not ident.startswith('point-'): return 0
        if ident.startswith(('grid-','baseline-guide-')): return 1
        return 2
    s.items.sort(key=layer)
    return s

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--round',required=True)
    parser.add_argument('--figure',choices=['all','navigation','mechanism'],default='all');args=parser.parse_args()
    for zh,dest in [(False,EN),(True,ZH)]:
        for fn in ([navigation,mechanism] if args.figure=='all' else [navigation] if args.figure=='navigation' else [mechanism]):
            if fn is navigation:
                # User-approved real-case Figure 3: preserve exact master assets.
                master=Path(__file__).resolve().parent/'navigation_refined'
                stem='nav3r_fig3_refined_'+('zh' if zh else 'en')
                snap=dest/'audit'/args.round;snap.mkdir(parents=True,exist_ok=True)
                for ext in ['svg','pdf','metrics.json']:
                    target=dest/'figures'/('navigation_interface.'+ext)
                    shutil.copy2(master/(stem+'.'+ext),target)
                    shutil.copy2(target,snap/target.name)
                continue
            s=fn(zh);s.save(dest/'figures')
            snap=dest/'audit'/args.round;snap.mkdir(parents=True,exist_ok=True)
            for ext in ['svg','pdf','metrics.json']:shutil.copy2(dest/'figures'/(s.name+'.'+ext),snap/(s.name+'.'+ext))
if __name__=='__main__':main()
