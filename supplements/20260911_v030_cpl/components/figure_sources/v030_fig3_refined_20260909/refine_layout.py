"""Install the refined native layout in this independent candidate directory."""
from pathlib import Path
HERE=Path(__file__).resolve().parent
p=HERE/'build_candidate.py';s=p.read_text(encoding='utf-8')
s=s.replace('W,H=1800,834','W,H=1800,960')
s=s.replace("('CN','simsun.ttc')","('CN','simsun.ttc'),('TI','timesi.ttf')")
s=s.replace("self.stem='nav3r_fig3_densecase_'","self.stem='nav3r_fig3_refined_'")
s=s.replace('size=30,color=INK,bold=False,anchor=\'start\'):', 'size=32,color=INK,bold=False,anchor=\'start\',italic=False,script=False):')
s=s.replace("else 'TB' if bold else 'T'", "else 'TB' if bold else 'TI' if italic else 'T'")
s=s.replace("'size':size})", "'size':size,'script':script})")
s=s.replace("font-family=\"Times New Roman, SimSun, serif\"", "font-family=\"Times New Roman, SimSun, serif\" font-style=\"{'italic' if italic else 'normal'}\"")
s=s.replace("min(t['size'] for t in self.boxes)*SCALE", "min(t['size'] for t in self.boxes if not t['script'])*SCALE")
s=s.replace("'standalone_candidate_not_installed':True}", "'standalone_candidate_not_installed':True,'geometry_projections':getattr(self,'geometry',{}),'arrows':getattr(self,'arrows',[])}")
s=s.replace("self.zh=zh; self.out=out; self.boxes=[]; self.n=0", "self.zh=zh; self.out=out; self.boxes=[]; self.n=0; self.arrows=[]; self.geometry={}")
s=s.replace("if arrow:\n            x,y=pts[-1]", "if arrow:\n            self.arrows.append({'points':pts,'color':color})\n            x,y=pts[-1]")
start=s.index('def draw(zh,out):');end=s.index("if __name__=='__main__':")
draw=r'''
def symbol(s,x,y,base,sub=None,sup=None,size=34,color=INK,anchor='start'):
    bw=pdfmetrics.stringWidth(base,'TI',size)
    sw=max(pdfmetrics.stringWidth(sub or '','TI',size*.67),pdfmetrics.stringWidth(sup or '','T',size*.67))
    width=bw+sw
    x=x-width/2 if anchor=='middle' else x-width if anchor=='end' else x
    s.text(x,y,base,size=size,color=color,italic=True)
    if sub:s.text(x+bw,y+size*.21,sub,size=size*.67,color=color,italic=True,script=True)
    if sup:s.text(x+bw,y-size*.43,sup,size=size*.67,color=color,script=True)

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
    s.line([(430,798),(454,798),(454,860),(483,860)],BLUE,2.2,arrow=True)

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
    s.line([(222,510),(222,578)],ORANGE,1.8,arrow=True)
    s.text(252,551,'pass','通过',size=30,color=ORANGE)
    s.text(32,604,'Accepted map','已接纳地图',size=34,bold=True,color=BLUE)
    gx0,gy0,gw,gh=22,619,421,421*800/1320
    s.image('accepted_map.png',gx0,gy0,gw,gh)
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
    s.text(487,569,'Disjoint shells (m) / capacity','互斥壳层（米）/ 容量',size=30,color=GRAY)
    for x,label,col,fill in [(487,'[0, 0.5] / 32',ORANGE,PEACH),(731,'(0.5, 1.5] / 20',GREEN,SAGE),(975,'(1.5, 3.0] / 12',VIOLET,LAVENDER)]:
        s.rect(x,585,230,36,'white',None,0)
        s.rect(x,589,8,25,fill,None,0)
        s.text(x+16,613,label,size=30,color=col)

    # Explicit sources and ports: PTv3 supplies both Key and Value.
    # The schematic operators do not claim saved tokens or attention weights.
    s.rect(483,642,292,62,'#F7F9FA',GRAY,5)
    s.text(629,668,'Candidate state + goal','候选状态 + 目标',size=30,anchor='middle')
    s.text(629,695,'goal: "chair"','目标：“椅子”',size=30,anchor='middle',color=GRAY)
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
        s.rect(x,784,68,42,fill,None,3)
        symbol(s,x+34,814,'u',str(j),size=32,color=INK,anchor='middle')
    s.text(1053.5,867,'Three shell contexts','三个壳层上下文',size=30,anchor='middle',color=GREEN)
    s.line([(1053.5,883),(1053.5,898)],GREEN,1.9,arrow=True)
    s.rect(900,899,307,58,'#EAF3E0',GREEN,5,1.6)
    s.text(1030,924,'Fuse contexts','融合上下文',size=30,anchor='middle',color=GREEN)
    s.text(1027,949,'Residual','残差',size=30,anchor='end',color=GREEN)
    symbol(s,1044,949,'Δh','i',size=32,color=GREEN)
    s.text(483,941,'*Semantics: objects only','*语义仅用于物体候选',size=30,color=GRAY)

    # C: two shared-state, shared-weight decoder evaluations and explicit outputs.
    lock(s,1572,82);s.text(1605,105,'Frozen weights','冻结参数',size=30,color=GRAY)
    s.box(1270,132,464,65,'Shared layer-3 state','共享第3层状态',fill='#F7F8FA',color=GRAY,size=33)
    s.line([(1502,197),(1502,228),(1415,228),(1415,304)],GRAY,1.8,arrow=True)
    s.line([(1502,228),(1662,228),(1662,420)],GRAY,1.8,arrow=True)
    s.circle(1502,228,3,GRAY,None)
    s.box(1258,295,103,58,'Gate','门控',fill='#EAF3E0',color=GREEN,size=31)
    s.line([(1361,324),(1395,324)],GREEN,2,arrow=True)
    s.circle(1415,324,20,'white',GREEN,1.9)
    s.text(1415,335,'+',size=37,color=GREEN,anchor='middle')
    s.line([(1415,344),(1415,420)],BLUE,2,arrow=True)
    s.text(1415,396,'Point path','点云分支',size=30,color=BLUE,anchor='middle')
    s.text(1662,396,'Baseline','基线分支',size=30,color=GRAY,anchor='middle')
    for x in [1310,1557]:
        s.rect(x,420,210,70,'#F7F8FA',GRAY,5)
        lock(s,x+12,442)
        s.text(x+121,464,'L4 + heads','L4 + 输出头',size=30,anchor='middle',color=GRAY)
    s.line([(1415,490),(1415,550)],BLUE,2,arrow=True)
    s.line([(1662,490),(1662,550)],GRAY,1.8,arrow=True)
    s.box(1305,550,220,58,'Point Ground','点云 Ground',fill='#F1F7FA',color=BLUE,size=31)
    s.box(1547,550,220,58,'Frozen Ground','冻结 Ground',fill='#F7F8FA',color=GRAY,size=31)
    s.line([(1415,608),(1415,657)],BLUE,1.9,arrow=True)
    s.line([(1662,608),(1662,657)],GRAY,1.9,arrow=True)
    s.text(1431,642,'A = 1',size=30,color=BLUE)
    s.text(1646,642,'A = 0',size=30,color=GRAY,anchor='end')
    s.rect(1339,657,399,90,'#F0EFF9',VIOLET,5,1.7)
    s.text(1538.5,693,'Same-state arbiter','同状态仲裁器',size=33,anchor='middle',color=VIOLET)
    s.text(1538.5,731,'A = 0: frozen Ground','A = 0：冻结 Ground',size=30,anchor='middle',color=VIOLET)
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

'''
s=s[:start]+draw+s[end:]
p.write_text(s,encoding='utf-8')
print('Independent refined layout installed.')
