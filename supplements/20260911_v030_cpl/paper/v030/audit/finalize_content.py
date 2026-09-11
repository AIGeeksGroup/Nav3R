from pathlib import Path
import json,re,difflib
V=Path(__file__).resolve().parents[2]
for name,stem,zh in [('v030','root',False),('v030_zh_literal_review','root_zh_literal',True)]:
 p=V/name/(stem+'.tex');s=p.read_text(encoding='utf-8')
 if not zh:
  s=s.replace('penalize decreases in Ground and Decision margins on baseline-correct online actions, with unit weight.', 'penalize decreases from baseline in the teacher-class best-positive Ground margin and the Decision class margin, with unit weight, when the baseline online action is correct.')
  s=s.replace('Prox@0.25m removes the \\textsc{Stop} requirement.', 'Prox@0.25m removes the \\textsc{Stop} requirement. The mechanism panel reports endpoint Prox and ProxSPL ($d_T\\leq0.25$), where ProxSPL weights Prox by path efficiency.')
  start=s.index('\\subsection{Which Properties of Reconstructed Memory Matter?}');end=s.index('\\subsection{Interface Diagnostics}',start)
  block=s[start:end].replace('StopSR/StopSPL','Prox/ProxSPL').replace('StopSR','Prox').replace('StopSPL','ProxSPL').replace('8.08 SR and 2.38 SPL','8.08 Prox and 2.38 ProxSPL').replace('SR points and','Prox points and').replace('SPL points,','ProxSPL points,')
  block=block.replace('the 95\\% interval for the equally weighted 36-scene contrast is', 'the equally weighted 36-scene contrast is 11.11 points, with 95\\% interval')
  # Distinguish mechanism evidence from the larger STOP-aware comparisons.
  block=block.replace('so it corroborates rather than replaces the larger baseline comparisons.', 'so this panel diagnoses memory content; the larger panels establish the STOP-aware baseline comparison.')
  s=s[:start]+block+s[end:]
  fig3=r'\caption{\textbf{Accepted geometry becomes local evidence before it can affect action.} (a) Metric calibration and depth-consistency checks precede atomic commit; a rejected proposal preserves the map/cache and resets the stream. (b) Candidate-centered shells expose frozen PTv3 content with 0.5/1.5/3.0m radii and 32/20/12 capacities. Geometry, quality, and object-only semantics guide keys; PTv3 supplies values. (c) A residual enters between frozen layers 3 and 4. The arbiter selects point-informed or frozen Ground logits at the same state; Decision remains frozen. Spatial sketches are schematic.}'
  fig4=r'\caption{\textbf{Memory interventions test geometry, object semantics, and scene-specific evidence.} All ten conditions use the same 66 episodes across 36 scenes. Rows are grouped by comparison purpose; blue marks correct reconstruction, dashed lines the frozen baseline, and open dots the three-replica mean. Prox/ProxSPL measure endpoint proximity within 0.25m without requiring \textsc{Stop}. Values are episode-weighted; each metric has its own axis. These are point estimates, with paired contrast uncertainty discussed in the text.}'
 else:
  s=s.replace('这些系统都没有把重建几何的原子准入、按候选项索引的读取与同状态回退相结合。\\method{} 在保留 MTU3D 生成器和任务头的同时加入该契约。','本文关注重建几何与既有策略之间的接口：在保留 MTU3D 生成器与任务头的同时，引入原子准入、按候选项索引的读取和同状态回退。')
  s=s.replace('两个阶段还以单位权重惩罚基线在线动作正确时 Ground 与 Decision 裕量的下降。','两个阶段还在基线在线动作正确时，以单位权重惩罚教师类别内最佳正例 Ground 裕量及 Decision 类别裕量相对基线的下降。')
  s=s.replace('Prox@0.25m 移除 \\textsc{Stop} 要求。','Prox@0.25m 移除 \\textsc{Stop} 要求。机制面板报告端点 Prox 与 ProxSPL（$d_T\\leq0.25$），其中 ProxSPL 以路径效率加权 Prox。')
  start=s.index('\\subsection{重建记忆的哪些属性重要？}');end=s.index('\\subsection{接口诊断}',start)
  block=s[start:end].replace('StopSR/StopSPL','Prox/ProxSPL').replace('StopSR','Prox').replace('StopSPL','ProxSPL').replace('个 SR 百分点','个 Prox 百分点').replace('个 SPL 百分点','个 ProxSPL 百分点')
  block=block.replace('等权 36 场景差值的 95\\% 区间为','等权 36 场景差值为 11.11 个百分点，95\\% 区间为')
  block=block.replace('因此它佐证而非取代更大的基线比较。','因此该面板用于诊断记忆内容；更大面板提供要求 STOP 的基线比较。')
  s=s[:start]+block+s[end:]
  fig3=r'\caption{\textbf{已接纳几何先成为局部证据，再影响动作。} (a) 度量标定与深度一致性检查先于原子提交；拒绝提议时保留地图/缓存并重置观测流。(b) 以候选项为中心的壳层提供冻结 PTv3 内容，半径为 0.5/1.5/3.0m，容量为 32/20/12。几何、质量与仅用于对象的语义引导键；PTv3 提供值。(c) 残差进入冻结第 3 层与第 4 层之间。仲裁器在相同状态下选择点云信息或冻结 Ground logits；Decision 保持冻结。空间图形为示意。}'
  fig4=r'\caption{\textbf{记忆干预检验几何、对象语义与场景特定证据。} 十个条件使用覆盖 36 个场景的相同 66 个回合。按对照目的分组；蓝色为正确重建，虚线为冻结基线，空心点为三个复本均值。Prox/ProxSPL 衡量 0.25m 内的端点接近度，不要求执行 \textsc{Stop}。数值按回合加权，各指标使用独立横轴。图中为点估计，配对差值的不确定性见正文。}'
 for asset,caption in [('navigation_interface',fig3),('mechanism_comparison',fig4)]:
  patt=r'(\\includegraphics\[width=\\textwidth\]\{figures/'+asset+r'\.pdf\}\n)\\caption\{.*?\}\n(\\label)'
  s,n=re.subn(patt,lambda m:m[1]+caption+'\n'+m[2],s,flags=re.S);assert n==1,(asset,n)
 p.write_text(s,encoding='utf-8')
 old=(V/name.replace('v030','v029')/(stem+'.tex')).read_text(encoding='utf-8')
 (V/name/'audit/source_diff_from_v029.patch').write_text(''.join(difflib.unified_diff(old.splitlines(True),s.splitlines(True),fromfile='v029/'+stem+'.tex',tofile='v030/'+stem+'.tex')),encoding='utf-8')
 facts=json.loads((V/'v030/results.facts.json').read_text(encoding='utf-8'))
 facts['v030_metric_definition_audit']={'mechanism66_success025_requires_stop':False,'mechanism66_labels':'Prox@0.25m and ProxSPL@0.25m','numerical_outcomes_unchanged':True,'source':'publication/objectnav_v187_v189_v191_cpl_20260901/results/mechanism66_final_20260905/formal_finalize_mechanism66_r11.log','coordinate_scene_weighted_prox_gap_pp':11.11111111111111,'main320_and_full983_stop_metrics_unchanged':True}
 (V/name/'results.facts.json').write_text(json.dumps(facts,ensure_ascii=False,indent=2),encoding='utf-8')
p=V/'v030/figure_source/draw_figures.py';s=p.read_text(encoding='utf-8').replace("'SR@0.25m (%)'","'Prox@.25m (%)'").replace("'SPL@0.25m (%)'","'ProxSPL@.25m (%)'");p.write_text(s,encoding='utf-8')
print('Final captions and measured mechanism metric definitions updated in both languages.')
