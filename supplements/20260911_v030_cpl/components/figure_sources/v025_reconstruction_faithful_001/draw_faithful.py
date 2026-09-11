"""Faithful, native structure with explicitly permitted local photo/render assets.

No whole-canvas raster, no AI scene generation, no tracing. SVG text stays live;
ReportLab embeds Times/SimSun. Both exports share a scene graph.
"""
from pathlib import Path
from xml.sax.saxutils import escape
import argparse, base64, hashlib, json, math
from PIL import Image
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/'source/original.png'
if not SOURCE.exists():SOURCE=ROOT.parents[1]/'versions/v024/figures/method_overview.png'
for n,f in [('T','times.ttf'),('TB','timesbd.ttf'),('TI','timesi.ttf'),('CN','simsun.ttc')]:
    pdfmetrics.registerFont(TTFont(n,'C:/Windows/Fonts/'+f,subfontIndex=0))
INK='#253341'; GRAY='#69737C'; RULE='#C7D0D9'; BLUE='#276C94'; WHITE='#FFFFFF'
TIME=['#EFAC7E','#A9CF89','#ABADE5']; EDGE=['#B97545','#649245','#7376B1']
W,H=1620,1000

class Figure:
    def __init__(self,zh=False):
        self.items=[]; self.labels=[]; self.zh=zh;self.serial=0
    def add(self,tag,id=None,**d):
        self.serial+=1;self.items.append((tag,id or f'{tag}-{self.serial}',d))
    def rect(self,x,y,w,h,fill=WHITE,stroke=RULE,r=0,sw=1.4,dash=False,id=None):
        self.add('rect',id,x=x,y=y,w=w,h=h,fill=fill,stroke=stroke,r=r,sw=sw,dash=dash)
    def path(self,cmd,color=INK,sw=1.8,arrow=False,fill=None,dash=False,id=None):
        self.add('path',id,cmd=cmd,color=color,sw=sw,arrow=arrow,fill=fill,dash=dash)
    def line(self,pts,**kw):self.path([('M',*pts[0])]+[('L',*p) for p in pts[1:]],**kw)
    def circle(self,x,y,r,fill=WHITE,stroke=BLUE,sw=1.7,id=None):
        self.add('circle',id,x=x,y=y,r=r,fill=fill,stroke=stroke,sw=sw)
    def text(self,x,y,en,cn=None,size=22,bold=False,italic=False,color=INK,anchor='start',id=None):
        value=cn if self.zh and cn is not None else en
        font='CN' if self.zh else 'TB' if bold else 'TI' if italic else 'T'
        for j,t in enumerate(value.split('\n')):
            yy=y+j*(size+5); width=pdfmetrics.stringWidth(t,font,size)
            x0=x-width/2 if anchor=='middle' else x-width if anchor=='end' else x
            self.labels.append(dict(text=t,x0=x0,y0=yy-size*.8,x1=x0+width,y1=yy+size*.22,size=size))
            self.add('text',f'{id}-{j}' if id else None,x=x,y=yy,value=t,size=size,font=font,bold=bold,italic=italic,color=color,anchor=anchor)
    def image(self,path,x,y,w,h,id):
        iw,ih=Image.open(path).size
        scale=min(w/iw,h/ih);nw,nh=iw*scale,ih*scale
        x+=(w-nw)/2;y+=(h-nh)/2;w,h=nw,nh
        self.add('image',id,path=str(path),x=x,y=y,w=w,h=h)
        return (x,y,w,h)
    def plus(self,x,y,id):
        self.circle(x,y,9,id=id)
        self.line([(x-4.5,y),(x+4.5,y)],color=BLUE,sw=1.5)
        self.line([(x,y-4.5),(x,y+4.5)],color=BLUE,sw=1.5)
    def stack(self,x,y,colors,id,w=29,h=91):
        self.rect(x-5,y-5,w+10,h+10,WHITE,RULE,r=6,sw=.9,id=id)
        gap=6;row=(h-gap*(len(colors)-1))/len(colors)
        for j,c in enumerate(colors):self.rect(x,y+j*(row+gap),w,row,c,None,id=f'{id}-token-{j}')
    def cache(self,x,y,colors,id,w=150,h=93):
        self.rect(x-6,y-6,w+12,h+12,None,EDGE[0],r=7,sw=2,dash=True,id=id)
        cw=(w-6*(len(colors)-1))/len(colors)
        for i,c in enumerate(colors):
            for j in range(3):self.rect(x+i*(cw+6),y+j*(h+6)/3,cw,(h-12)/3,c,None,id=f'{id}-v{i}-p{j}')
    def loop(self,x,y,w,h,id,color=INK):
        self.path([('M',x+w,y+h),('C',x-w*.05,y+h,x-w*.05,y,x+w,y)],color=color,sw=2,arrow=True,id=id)

    def save(self,out,name):
        out.mkdir(parents=True,exist_ok=True)
        scale=504/W
        c=canvas.Canvas(str(out/(name+'.pdf')),pagesize=(504,H*scale),pageCompression=1,
                        initialFontName='CN' if self.zh else 'T',initialFontSize=22)
        c.setTitle('CC-STream3R reconstruction - author review');c.scale(scale,scale)
        family='Times New Roman, SimSun, serif' if self.zh else 'Times New Roman, Nimbus Roman, serif'
        sizes=sorted({d['size'] for tag,_,d in self.items if tag=='text'})
        xml=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-labelledby="title desc">',
             '<title id="title">CC-STream3R reconstruction: faithful backbone layout</title>',
             '<desc id="desc">Native editable modules, tokens, cache, arrows and text. Only the individually identified photographic/render regions are raster, explicitly permitted by the author. See the caption for their provenance.</desc>',
             '<style>text{font-family:'+family+'}'+''.join(f'.s{s}'+'{font-size:'+str(s)+'px}' for s in sizes)+'</style>',
             '<defs><marker id="arrow" markerWidth="6.4" markerHeight="4.8" refX="6.1" refY="2.4" markerUnits="userSpaceOnUse" orient="auto"><path d="M0 0L6.4 2.4L0 4.8Z" fill="#253341"/></marker></defs>']
        def paint(d):
            c.setLineWidth(d.get('sw',1.4));c.setDash([7,5] if d.get('dash') else [])
            if d.get('fill'):c.setFillColor(HexColor(d['fill']))
            if d.get('stroke'):c.setStrokeColor(HexColor(d['stroke']))
        for tag,id,d in self.items:
            if tag=='text':
                xml.append(f'<text id="{id}" x="{d["x"]}" y="{d["y"]}" class="s{d["size"]}" font-weight="{"bold" if d["bold"] else "normal"}" font-style="{"italic" if d["italic"] else "normal"}" fill="{d["color"]}" text-anchor="{d["anchor"]}">{escape(d["value"])}</text>')
                c.setFont(d['font'],d['size']);c.setFillColor(HexColor(d['color']))
                {'start':c.drawString,'middle':c.drawCentredString,'end':c.drawRightString}[d['anchor']](d['x'],H-d['y'],d['value'])
            elif tag=='rect':
                da=' stroke-dasharray="7 5"' if d['dash'] else ''
                xml.append(f'<rect id="{id}" x="{d["x"]}" y="{d["y"]}" width="{d["w"]}" height="{d["h"]}" rx="{d["r"]}" fill="{d["fill"] or "none"}" stroke="{d["stroke"] or "none"}" stroke-width="{d["sw"]}"{da}/>')
                paint(d);c.roundRect(d['x'],H-d['y']-d['h'],d['w'],d['h'],d['r'],stroke=bool(d['stroke']),fill=bool(d['fill']))
            elif tag=='circle':
                xml.append(f'<circle id="{id}" cx="{d["x"]}" cy="{d["y"]}" r="{d["r"]}" fill="{d["fill"] or "none"}" stroke="{d["stroke"] or "none"}" stroke-width="{d["sw"]}"/>')
                paint(d);c.circle(d['x'],H-d['y'],d['r'],stroke=bool(d['stroke']),fill=bool(d['fill']))
            elif tag=='image':
                raw=Path(d['path']).read_bytes();data=base64.b64encode(raw).decode()
                xml.append(f'<image id="{id}" x="{d["x"]}" y="{d["y"]}" width="{d["w"]}" height="{d["h"]}" href="data:image/png;base64,{data}" preserveAspectRatio="none"/>')
                c.drawImage(d['path'],d['x'],H-d['y']-d['h'],d['w'],d['h'],mask='auto')
            elif tag=='path':
                ds=' '.join(cmd+' '+' '.join(map(str,args)) for cmd,*args in d['cmd'])
                da=' stroke-dasharray="7 5"' if d['dash'] else ''
                ar=' marker-end="url(#arrow)"' if d['arrow'] else ''
                xml.append(f'<path id="{id}" d="{ds}" fill="{d["fill"] or "none"}" stroke="{d["color"]}" stroke-width="{d["sw"]}" stroke-linecap="round" stroke-linejoin="round"{da}{ar}/>')
                c.setLineWidth(d['sw']);c.setStrokeColor(HexColor(d['color']));c.setDash([7,5] if d['dash'] else [])
                p=c.beginPath()
                for cmd,*args in d['cmd']:
                    q=[v if k%2==0 else H-v for k,v in enumerate(args)]
                    if cmd=='M':p.moveTo(*q)
                    elif cmd=='L':p.lineTo(*q)
                    elif cmd=='C':p.curveTo(*q)
                    elif cmd=='Z':p.close()
                if d['fill']:c.setFillColor(HexColor(d['fill']))
                c.drawPath(p,stroke=1,fill=bool(d['fill']));c.setDash()
                if d['arrow']:
                    last=d['cmd'][-1];x,y=last[-2:]
                    a,b=last[-4:-2] if last[0]=='C' else d['cmd'][-2][-2:]
                    ang=math.atan2(y-b,x-a)
                    pts=[(x,y),(x-6.4*math.cos(ang)+2.4*math.sin(ang),y-6.4*math.sin(ang)-2.4*math.cos(ang)),(x-6.4*math.cos(ang)-2.4*math.sin(ang),y-6.4*math.sin(ang)+2.4*math.cos(ang))]
                    pp=c.beginPath();pp.moveTo(pts[0][0],H-pts[0][1])
                    for xx,yy in pts[1:]:pp.lineTo(xx,H-yy)
                    pp.close();c.setFillColor(HexColor(d['color']));c.drawPath(pp,fill=1,stroke=0)
        xml.append('</svg>');(out/(name+'.svg')).write_text('\n'.join(xml),encoding='utf-8');c.showPage();c.save()
        errs=[]
        for a in self.labels:
            if a['x0']<0 or a['y0']<0 or a['x1']>W or a['y1']>H:errs.append(['canvas',a['text']])
        for i,a in enumerate(self.labels):
            for b in self.labels[i+1:]:
                if min(a['x1'],b['x1'])>max(a['x0'],b['x0'])+1 and min(a['y1'],b['y1'])>max(a['y0'],b['y0'])+1:errs.append(['text_overlap',a['text'],b['text']])
        report={'errors':errs,'minimum_font_pt':min(a['size'] for a in self.labels)*scale,'text_count':len(self.labels),
                'raster_regions':[{'id':id,'source':d['path'],'bbox':[d['x'],d['y'],d['w'],d['h']]} for tag,id,d in self.items if tag=='image'],
                'native_structure_count':sum(tag not in ('text','image') for tag,_,d in self.items), 'labels':self.labels}
        (out/(name+'.audit.json')).write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        print(name,'errors:',errs)

def crop_original():
    out=ROOT/'original_assets';out.mkdir(exist_ok=True)
    im=Image.open(SOURCE)
    rects={'rgb1':(20,98,153,197),'rgb2':(20,280,153,379),'rgb3':(20,468,153,566),
           'global1':(725,31,840,112),'conf_global1':(842,32,959,112),
           'local1':(734,134,833,206),'conf_local1':(846,134,943,206),
           'global2':(735,230,836,312),'conf_global2':(843,230,949,312),
           'local2':(734,336,833,409),'conf_local2':(846,336,943,409),
           'global3':(729,445,839,523),'conf_global3':(842,445,951,523),
           'local3':(734,545,833,618),'conf_local3':(846,545,943,618),
           'two':(984,49,1404,320),'more':(984,349,1404,621)}
    for name,bb in rects.items():
        region=im.crop(bb)
        if name in ('two','more'):
            from PIL import ImageDraw
            ImageDraw.Draw(region).rectangle((0,0,107,30),fill='white')
        region.save(out/(name+'.png'))
    (ROOT/'original_crop_manifest.json').write_text(json.dumps({'source':str(SOURCE),'sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),'regions':rects,'note':'Local raster crops only. The old Two/More Views heading is erased in a white, scene-free corner and retyped as vector. Original input-photo patch grids and camera frustums within scene renders remain raster. All surrounding architecture is native vector.'},indent=2),encoding='utf-8')

def build(zh=False,real=False,round_no=1):
    s=Figure(zh)
    s.text(20,32,'CC-STream3R','CC-STream3R',size=29,bold=True)
    s.text(253,32,'Geometric hints enrich a causal reconstruction stream','几何提示增强因果重建流',size=25,color=GRAY)
    s.rect(1110,14,18,22,'#89959E',None,id='camera-token-legend')
    s.text(1139,32,'Camera token','相机词元',size=22,color=GRAY)
    s.rect(1352,14,18,22,'#D4DADF',None,id='register-token-legend')
    s.text(1381,32,'Register token','寄存器词元',size=22,color=GRAY)
    # As in the original: two steps in one decoder, then the next streamed step.
    s.rect(394,59,298,442,'#F5F8FD','#A7BBDC',r=8,id='decoder-first-two-steps')
    s.rect(394,574,298,203,'#F5F8FD','#A7BBDC',r=8,id='decoder-next-step')
    s.text(674,89,'Causal decoder','因果解码器',anchor='end',size=24)
    s.text(410,600,'Decoder','解码器',size=24)
    centers=[180,410,655]
    for i,y in enumerate(centers):
        col=TIME[i]
        # RGB, frozen ViT, conditioned add, special-token concatenate, patch stack.
        imagepath=ROOT/'assets'/f'rgb_{i+1}.png' if real else ROOT/'original_assets'/f'rgb{i+1}.png'
        s.image(imagepath,20,y-55,141,106,f'rgb-view-{i+1}')
        s.rect(20,y-55,141,106,None,RULE,r=0,sw=1)
        s.text(90,y+78,f'Image {i+1}',f'图像 {i+1}',anchor='middle',italic=True,size=22)
        s.line([(161,y),(186,y)],arrow=True,id=f'rgb-to-vit-{i+1}')
        s.path([('M',186,y-56),('L',259,y-28),('L',259,y+28),('L',186,y+56),('Z',)],fill='#FFF6D9',color='#8E8467',sw=1.8,id=f'frozen-vit-{i+1}')
        s.text(220,y-8,'ViT','ViT',size=22,anchor='middle')
        s.text(220,y+18,'Encoder','编码器',size=22,anchor='middle')
        s.line([(259,y),(278,y)],arrow=True)
        s.plus(288,y,f'hint-fusion-{i+1}')
        # Compact hint port: the branch is fully defined in the bottom inset.
        s.rect(226,y-105,94,39,'#E5F2F7',BLUE,r=5,id=f'hint-port-{i+1}')
        s.text(273,y-79,f'Hint {i+1}',f'提示 {i+1}',size=22,color=BLUE,anchor='middle')
        s.line([(273,y-66),(288,y-52),(288,y-10)],color=BLUE,arrow=True,id=f'hint-add-edge-{i+1}')
        s.line([(298,y),(325,y)],arrow=True)
        s.stack(330,y-45,[col]*3,f'conditioned-tokens-{i+1}')
        # Special tokens appended after conditioning; no old trainable-token flames.
        s.rect(337,y-108,18,22,'#89959E',None,id=f'camera-token-{i+1}')
        s.rect(361,y-108,18,22,'#D4DADF',None,id=f'register-token-{i+1}')
        s.line([(367,y-84),(367,y-66),(345,y-66),(345,y-51)],arrow=True,id=f'special-token-concat-{i+1}')
        s.line([(364,y),(389,y)],arrow=True)
        # Decoder tokens, self attention and causal cache consumption.
        sy=y-46
        s.line([(394,y),(404,y),(404,y+38),(439,y+38)],arrow=True,id=f'decoder-input-route-{i+1}')
        s.stack(446,sy,[col]*3,f'self-tokens-{i+1}')
        s.loop(411,sy+13,29,60,f'self-attention-loop-{i+1}')
        s.text(451,sy+122,'Self attn.','自注意力',anchor='middle',size=22)
        s.line([(486,sy+46),(519,sy+46)],arrow=True)
        if i==0:
            s.cache(531,sy,[col],f'kv-init',w=29,h=91)
            s.text(598,sy+122,'Cache init.','缓存初始化',anchor='middle',size=22)
            s.line([(571,sy+46),(692,y)],arrow=False)
        else:
            old=TIME[:i]
            s.cache(529,sy,old,f'past-kv-{i+1}',w=48 if i==2 else 29,h=91)
            sx=618
            s.stack(sx,sy,[col]*3,f'causal-current-{i+1}')
            s.path([('M',sx+14,sy-8),('C',sx+10,sy-24,552,sy-24,548,sy-8)],arrow=True,id=f'causal-attention-loop-{i+1}')
            s.text(604,sy+122,'Causal attn.','因果注意力',anchor='middle',size=22)
            s.line([(657,sy+46),(692,y)],arrow=False)
        s.line([(692,y),(727,y)],arrow=True,id=f'decoder-output-{i+1}')
        s.stack(733,y-44,[col]*3,f'output-tokens-{i+1}')
        # Two output branches, preserving the original global/local arrangement.
        gx, lx = 813, 952
        ports={}
        if not real:
            for nm,xx,yy in [('global',gx,y-108),('conf_global',lx,y-108),('local',gx,y+9),('conf_local',lx,y+9)]:
                ports[nm]=s.image(ROOT/'original_assets'/f'{nm}{i+1}.png',xx,yy,126,75,f'{nm}-illustration-{i+1}')
            s.text(942,y-13,'Global XYZ / confidence','全局 XYZ / 置信度',anchor='middle',size=22,italic=True)
            s.text(942,y+110,'Local depth / confidence','局部深度 / 置信度',anchor='middle',size=22,italic=True)
        else:
            ports['global']=s.image(ROOT/'assets'/f'global_{i+1}.png',gx,y-108,258,84,f'global-measured-{i+1}')
            ports['local']=s.image(ROOT/'assets'/f'local_depth_{i+1}.png',gx+65,y+9,126,75,f'local-derived-{i+1}')
            s.text(942,y-3,'Global point map','全局点图',anchor='middle',size=22,italic=True)
            s.text(942,y+110,'Local axial depth','局部轴向深度',anchor='middle',size=22,italic=True)
        for nm in ['global','local']:
            px,py,pw,ph=ports[nm];cy=py+ph/2
            s.line([(772,y),(795,y),(795,cy),(px-2,cy)],arrow=True,id=f'{nm}-output-{i+1}')
    # Temporal memory bridges; colors denote the view origin, not training status.
    for yy,colors,ww in [(535,TIME[:2],216),(806,TIME,276)]:
        xx=543-ww/2
        s.rect(xx,yy-22,ww,42,None,EDGE[0],r=7,sw=2,dash=True,id=f'memory-cache-{len(colors)}')
        for i,col in enumerate(colors):
            for j in range(3):s.rect(xx+8+i*(ww-16)/len(colors)+j*(ww-16)/len(colors)/3,yy-14,(ww-16)/len(colors)/3-5,26,col,None)
        s.text(543,yy+6,'Memory cache','记忆缓存',size=23,anchor='middle')
    s.line([(543,501),(543,511)],arrow=True,id='write-cache-after-second')
    s.line([(543,557),(543,572)],arrow=True,id='read-cache-next-step')
    s.line([(543,777),(543,782)],arrow=True,id='write-cache-after-third')
    s.text(90,761,'. . .',size=28,anchor='middle',bold=True)
    s.text(90,794,'Streaming RGB','流式 RGB 输入',anchor='middle',size=23,bold=True)
    # Rich scene reconstructions remain large, exactly as in the reference.
    for yy,n,title,cn,nm in [(64,2,'Two views','两个视图','two'),(414,5,'More views','更多视图','more')]:
        s.rect(1107,yy,493,330,WHITE,'#AEB8C0',r=4,sw=1.8,id=f'incremental-panel-{n}')
        s.text(1124,yy+32,title,cn,size=26,italic=True)
        pp=ROOT/'assets'/f'cloud_first_{n}.png' if real else ROOT/'original_assets'/f'{nm}.png'
        s.image(pp,1116,yy+46,475,273,f'incremental-render-{n}')
    s.text(1352,785,'Incremental 3D reconstruction','增量三维重建',anchor='middle',size=25,bold=True)
    s.text(942,792,'Prediction heads','预测头',anchor='middle',size=23,bold=True)
    # New CC content is a subordinate inset, not a replacement for the rich backbone.
    s.rect(20,838,1580,99,'#F1F7FA','#8EAFC3',r=7,id='cc-conditioning-inset')
    s.text(36,863,'CC conditioning','CC 条件化',size=23,bold=True,color=BLUE)
    s.text(36,895,'D: depth   M: validity','D：深度   M：有效性',size=22)
    s.text(36,922,'C: confidence','C：置信度',size=22)
    s.rect(264,851,299,70,WHITE,BLUE,r=5)
    s.text(413,880,'PatchEmbed + LayerNorm','图像块嵌入 + 层归一化',size=22,anchor='middle')
    s.text(413,907,'[D, M, C] to hint tokens','[D, M, C] 转为提示词元',size=22,anchor='middle')
    s.line([(563,886),(599,886)],color=BLUE,arrow=True)
    s.rect(601,851,281,70,WHITE,BLUE,r=5)
    s.text(741,880,'Validity / confidence scaling','有效性 / 置信度缩放',size=22,anchor='middle')
    s.text(741,907,'Global gate: tanh(g)','全局门控：tanh(g)',size=22,anchor='middle')
    s.line([(882,886),(917,886)],color=BLUE,arrow=True)
    s.text(933,882,'Gated hints: added after the RGB encoder','门控后的提示：在 RGB 编码后相加',size=22,color=BLUE)
    s.text(933,909,'MVSplat hints (reconstruction) / sensor depth (ObjectNav)','MVSplat 提示（重建）/ 传感器深度（ObjectNav）',size=22)
    if real:
        s.text(20,970,'Real CC-STream3R archive: five-view training-scene illustration; cumulative subsets, not separate online runs.',
               '真实 CC-STream3R 存档：五视图训练场景示例；展示累积子集，并非分别运行的在线重建。',size=22,color=GRAY)
    else:
        s.text(20,970,'Architecture updated to CC-STream3R; scene insets retained from the ICLR backbone illustration, not new CC results.',
               '结构已更新为 CC-STream3R；场景小图保留自 ICLR 骨架示意，不代表新的 CC 实验结果。',size=22,color=GRAY)
    return s

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--round',type=int,default=1);ap.add_argument('--real',action='store_true');args=ap.parse_args()
    crop_original()
    out=ROOT/f'round_{args.round:02d}'
    for zh in [False,True]:
        name=('current_cc' if args.real else 'faithful_kitchen')+('_zh' if zh else '_en')
        build(zh,args.real,args.round).save(out,name)
