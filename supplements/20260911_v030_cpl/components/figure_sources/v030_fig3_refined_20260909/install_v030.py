"""Install the user-approved refined figure; preserve body/data and prior release."""
from pathlib import Path
import hashlib,json,re,shutil,difflib,subprocess,os,concurrent.futures
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[3]; V=ROOT/'paper/icra2027/versions'
AUDIT=V/'v030/audit/figure3_install_20260909'; AUDIT.mkdir(parents=True,exist_ok=True)
BACK=AUDIT/'before'; BACK.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
captions={
'en':r'''\caption{\textbf{Admitted geometry reaches a frozen policy through local readout and reversible arbitration.} (a) Nav3R calibrates and admits updates to metric memory; rejection preserves the map/cache and resets the stream. (b) Candidate-centered, disjoint shells expose local PTv3 content. PTv3 supplies both keys and values; geometry, quality, and object-only semantics additionally condition keys. (c) A gated residual enters between frozen layers 3 and 4. Both decoder evaluations share frozen weights; $A_t$ selects Ground, while Decision remains baseline. RGB and geometry show an audited ObjectNav replay. The displayed candidate illustrates local support at an early guarded state ($A_t=0$), not the executed waypoint. Rings are horizontal sections of 3D shells; feature blocks depict the mechanism, not measured attention.}''',
'zh':r'''\caption{\textbf{已接纳几何通过局部读取和可回退仲裁接入冻结策略。} (a) Nav3R 对更新进行度量标定与接纳检查；拒绝时保留地图/缓存并重置观测流。(b) 以候选项为中心的互斥壳层提供局部 PTv3 内容。PTv3 同时提供键和值；几何、质量及仅用于物体候选的语义额外调节键。(c) 门控残差注入冻结的第 3 与第 4 层之间。两次解码共享冻结权重，$A_t$ 选择 Ground，Decision 始终来自基线。RGB 与几何来自经核验的 ObjectNav 回放；所示候选用于说明早期保护状态（$A_t=0$）下的局部支撑，并非执行航点。圆环表示三维壳层的水平截面；特征块表示机制，而非实测注意力。}'''
}
items=[('en','v030','root'),('zh','v030_zh_literal_review','root_zh_literal')]
protected={}; installed={}
for lang,ver,entry in items:
 d=V/ver;b=BACK/ver;b.mkdir(exist_ok=True)
 # Snapshot all manuscript/figure source bytes relevant to the authorized change.
 for f in [*d.glob('*.tex'),*d.glob('*.pdf'),*d.glob('*.bib'),*d.glob('*.cls'),*d.glob('*.bst'),*d.glob('*.json'),*d.glob('README.md'),*(d/'figures').glob('*')]:
  if not f.is_file():continue
  rel=f.relative_to(V);protected[str(rel)]=sha(f); dst=BACK/rel;dst.parent.mkdir(parents=True,exist_ok=True)
  if dst.exists():raise RuntimeError('Backup already exists: '+str(dst))
  shutil.copy2(f,dst)
 tex=d/(entry+'.tex');old=tex.read_text(encoding='utf-8')
 pat=r'(?<=\\includegraphics\[width=\\textwidth\]\{figures/navigation_interface\.pdf\}\n)\\caption\{[^\n]*\}'
 new,n=re.subn(pat,lambda _:captions[lang],old);assert n==1
 tex.write_text(new,encoding='utf-8',newline='\n')
 assert re.sub(pat,'CAPTION',new)==re.sub(pat,'CAPTION',old)
 (AUDIT/(ver+'_caption.patch')).write_text(''.join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),fromfile=ver+'/'+entry+'.tex (before)',tofile=ver+'/'+entry+'.tex')),encoding='utf-8')
 for ext in ['pdf','svg','metrics.json']:
  src=HERE/'deliverables'/f'nav3r_fig3_refined_{lang}.{ext}'
  dst=d/'figures'/f'navigation_interface.{ext}';shutil.copy2(src,dst);assert sha(src)==sha(dst)
  installed[str(dst.relative_to(V))]={'source':str(src),'sha256':sha(src)}
archive=V/'Nav3R_v030_bilingual_sources.zip';shutil.copy2(archive,BACK/archive.name)
(AUDIT/'before_hashes.json').write_text(json.dumps(protected,indent=2))
(AUDIT/'installed_assets.json').write_text(json.dumps(installed,indent=2))
# Package a stable approved master and its native generation source.
master=V/'v030/figure_source/navigation_refined';master.mkdir(exist_ok=True)
for name in ['build_candidate.py','provenance.json','CAPTION.md']:
 shutil.copy2(HERE/name,master/name)
shutil.copytree(HERE/'assets',master/'assets')
for lang,_,_ in items:
 for ext in ['pdf','svg','metrics.json']:
  shutil.copy2(HERE/'deliverables'/f'nav3r_fig3_refined_{lang}.{ext}',master/f'nav3r_fig3_refined_{lang}.{ext}')
gen=V/'v030/figure_source/draw_figures.py';shutil.copy2(gen,BACK/'draw_figures.py')
old=gen.read_text(encoding='utf-8')
needle="            s=fn(zh);s.save(dest/'figures')"
replace="""            if fn is navigation:
                # User-approved real-case Figure 3: preserve exact master assets.
                master=Path(__file__).resolve().parent/'navigation_refined'
                stem='nav3r_fig3_refined_'+('zh' if zh else 'en')
                snap=dest/'audit'/args.round;snap.mkdir(parents=True,exist_ok=True)
                for ext in ['svg','pdf','metrics.json']:
                    target=dest/'figures'/('navigation_interface.'+ext)
                    shutil.copy2(master/(stem+'.'+ext),target)
                    shutil.copy2(target,snap/target.name)
                continue
            s=fn(zh);s.save(dest/'figures')"""
assert old.count(needle)==1;gen.write_text(old.replace(needle,replace),encoding='utf-8')

def build(item):
 lang,ver,entry=item;d=V/ver;env=dict(os.environ,TECTONIC_CACHE_DIR=str(ROOT/'tools/tectonic/cache'))
 p=subprocess.run([str(ROOT/'tools/tectonic/bin/tectonic.exe'),'-X','compile',entry+'.tex','--keep-logs','--keep-intermediates'],cwd=d,env=env,capture_output=True)
 (AUDIT/(lang+'_compile.txt')).write_bytes(p.stdout+b'\n'+p.stderr)
 print(lang,'exit',p.returncode,p.stdout.decode(errors='replace')[-700:],p.stderr.decode(errors='replace')[-600:],flush=True)
 return p.returncode
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool: codes=list(pool.map(build,items))
assert not any(codes),codes
