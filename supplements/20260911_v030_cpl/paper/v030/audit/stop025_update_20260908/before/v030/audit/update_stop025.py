"""Authorized in-place v030 update from the report's 2026-09-08 Section 7."""
from pathlib import Path
import json, hashlib, shutil, difflib

EN = Path(__file__).resolve().parents[1]
V = EN.parent
ZH = V / 'v030_zh_literal_review'
PROJECT = V.parents[2]
CPL = PROJECT / 'publication/objectnav_v187_v189_v191_cpl_20260901'
UPDATE = EN / 'audit/stop025_update_20260908'
assert not UPDATE.exists(), 'Update already started; do not blindly repeat.'
UPDATE.mkdir()

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
protected = {}
for folder in [EN, ZH]:
    files = [p for p in folder.iterdir() if p.is_file()]
    for sub in ['figures', 'figure_source', 'logs']:
        if (folder / sub).exists(): files += [p for p in (folder / sub).rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    files += [p for p in (folder / 'audit').iterdir() if p.is_file() and p.suffix in ['.json', '.py', '.patch']]
    for p in files:
        rel = p.relative_to(V)
        dest = UPDATE / 'before' / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dest)
        protected[rel.as_posix()] = sha(p)
archive = V / 'Nav3R_v030_bilingual_sources.zip'
shutil.copy2(archive, UPDATE / 'before' / archive.name)
protected[archive.name] = sha(archive)
(UPDATE / 'before_sha256.json').write_text(json.dumps(protected, indent=2), encoding='utf-8')

source = CPL / 'results/mechanism66_stop025_20260908/analysis_stop025.json'
report = CPL / 'reports/CPL机制对照完整66结果_20260905.md'
code = CPL / 'scripts/analyze_cpl66_stop025.py'
d = json.loads(source.read_text(encoding='utf-8'))
assert d['status'] == 'passed_record_and_metric_audit'
assert d['secondary_analysis'] and not d['navigation_rerun']
assert sha(code) == d['code_sha256']
assert len(d['STOP_and_identity_audit']) == 10
for a in d['STOP_and_identity_audit'].values():
    assert a['identity_set_exact'] and a['boolean_STOP_count'] == 66
    assert a['missing_STOP_count'] == 0 and a['STOP_trace_agreement_count'] == 66
    assert a['exact025_boundary_count'] == 0
for p in [source, report, code]: shutil.copy2(p, UPDATE / p.name)
(UPDATE / 'source_manifest.json').write_text(json.dumps({str(p):sha(p) for p in [source,report,code]},ensure_ascii=False,indent=2),encoding='utf-8')

facts_path = EN / 'results.facts.json'
facts = json.loads(facts_path.read_text(encoding='utf-8'))
m = facts['objectnav_mechanism_66_complete']
old_m = json.loads(json.dumps(m))
m['historical_endpoint_analysis_source'] = m['analysis_source']
m['analysis_source'] = source.as_posix()
m['report_section'] = '7. 2026-09-08 STOP-required secondary reanalysis'
m['reported_metrics_note'] = 'StopSR/StopSPL@0.25 require explicit STOP and final DTG <=0.25m. SoftSPL and DTG retain their original definitions. All displayed means and primary contrast CIs are episode weighted.'
mapping = {'sr_025':'stop_sr025','spl_025':'stop_spl025','softspl':'soft_spl','final_dtg_m':'final_dtg_m'}
m['conditions_percent_except_dtg_m'] = {
    name:{out:round(row[src]*(1 if out=='final_dtg_m' else 100),3 if out=='final_dtg_m' else 2) for out,src in mapping.items()}
    for name,row in d['summaries'].items()}
m['correct_minus_comparator_percentage_points'] = {}
for name, comp in d['comparisons'].items():
    values = {}
    for out,src in mapping.items():
        scale = 1 if out=='final_dtg_m' else 100
        digits = 3 if out=='final_dtg_m' else 2
        values[out] = round(comp[src]['correct_minus_control']*scale,digits)
        values[out+'_ci95'] = [round(x*scale,digits) for x in comp[src]['episode_weighted_scene_cluster_ci95']]
    m['correct_minus_comparator_percentage_points'][name.removeprefix('correct_vs_')] = values
m['bootstrap'] = d['bootstrap']
m['bootstrap']['estimand'] = 'Episode-weighted means; resample 36 scenes with replacement, retain all paired episodes and divide by sampled episode count.'
m['wrong_scene_mean_definition'] = d['summaries']['wrong_scene_mean']['definition']
m['STOP_and_identity_audit'] = d['STOP_and_identity_audit']
m['scene_equal_sensitivity_source'] = source.as_posix()
changed = []
for k, row in m['conditions_percent_except_dtg_m'].items():
    for metric,value in row.items():
        if old_m['conditions_percent_except_dtg_m'][k][metric] != value:
            changed.append({'condition':k,'metric':metric,'before':old_m['conditions_percent_except_dtg_m'][k][metric],'after':value})
assert changed == [{'condition':'ptv3_zero','metric':'sr_025','before':37.88,'after':36.36},{'condition':'ptv3_zero','metric':'spl_025','before':8.9,'after':8.72}]
facts['v030_metric_definition_audit'] = {
    'mechanism66_success025_requires_stop':True,
    'mechanism66_labels':'StopSR@0.25m and StopSPL@0.25m',
    'source':source.as_posix(), 'source_sha256':sha(source),
    'secondary_analysis':True, 'navigation_rerun':False,
    'changed_display_values':changed,
    'ci_estimand':'episode-weighted scene-cluster paired bootstrap',
    'main320_and_full983_stop_metrics_unchanged':True}
facts_path.write_text(json.dumps(facts,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

changes = []
def para(s, prefix, replacement, language, reason):
    matches = [p for p in s.split('\n\n') if p.startswith(prefix)]
    assert len(matches) == 1, (language,prefix,len(matches))
    old = matches[0]
    changes.append({'language':language,'reason':reason,'before':old,'after':replacement})
    return s.replace(old,replacement,1)

en = (EN/'root.tex').read_text(encoding='utf-8')
en = para(en,'Let $d_0,d_T$ be initial',r'''Let $d_0,d_T$ be initial and terminal navmesh geodesic distances to the nearest official target viewpoint, and $L$ the sum of 3D agent displacements over primitive actions, including the initial scan. StopSR@0.10m equals $\mathbf1[\textsc{Stop}\wedge d_T<0.10]$, analogously at 0.25m; Prox removes the \textsc{Stop} requirement. The full split and mechanism panel report post-hoc StopSR/SPL@0.25m requiring \textsc{Stop} and $d_T\leq0.25$; neither has boundary cases. With $\eta=d_0/\max(d_0,L)$, SPL is success times $\eta$, and SoftSPL is $\max(0,1-d_T/d_0)\eta$. Values and deltas are episode-weighted. We use 100,000 fixed-seed scene bootstrap draws: the full and mechanism panels resample 36 scenes with all paired episodes, retaining episode weighting; the primary and diagnostic panels resample scene-mean differences with equal scene weights. Intervals are unadjusted for multiple comparisons. The policy selects waypoints; GreedyGeodesicFollower supplies primitive actions without the target coordinate.''','EN','Align mechanism STOP definition and bootstrap estimand')
old_caption = r'''\caption{\textbf{Memory interventions test geometry, object semantics, and scene-specific evidence.} All ten conditions use the same 66 episodes across 36 scenes. Rows are grouped by comparison purpose; blue marks correct reconstruction, dashed lines the frozen baseline, and open dots the three-replica mean. Prox/ProxSPL measure endpoint proximity within 0.25m without requiring \textsc{Stop}. Values are episode-weighted; each metric has its own axis. These are point estimates, with paired contrast uncertainty discussed in the text.}'''
new_caption = r'''\caption{\textbf{Memory interventions test geometry, object semantics, and scene-specific evidence.} All ten conditions use the same 66 episodes across 36 scenes. Rows are grouped by comparison purpose; blue marks correct reconstruction, dashed lines the frozen baseline, and open dots the three-replica mean, averaged within each episode. StopSR/StopSPL require \textsc{Stop} within 0.25m of a target viewpoint. Values are episode-weighted; each metric has its own axis. These are point estimates; paired contrast uncertainty is discussed in the text.}'''
assert en.count(old_caption)==1
en=en.replace(old_caption,new_caption)
start=en.index(r'\subsection{Which Properties of Reconstructed Memory Matter?}')
end=en.index(r'\subsection{Interface Diagnostics}',start)
new_section=r'''\subsection{Which Properties of Reconstructed Memory Matter?}

Correct reconstruction leads all four point estimates under STOP-aware evaluation (Fig.~\ref{fig:mechanism66}), with StopSR/StopSPL@0.25m gains of 7.58/1.61 percentage points over baseline and 7.58/1.87 over Raw RGB-D. These comparisons use the shared interface, not separately trained raw-depth systems.

Coordinate corruption gives a 12.12-point StopSR gap (95\% CI $[+4.35,+20.63]$) and a 2.99-point StopSPL gap ($[+0.88,+5.28]$). PTv3-zero yields gaps of 10.61 StopSR, 3.39 StopSPL, and 2.75 SoftSPL points, with intervals $[+1.49,+20.00]$, $[+0.99,+6.28]$, and $[+0.37,+5.55]$.

Correct reconstruction exceeds the wrong-scene mean by 8.08 StopSR and 2.38 StopSPL points (intervals $[-0.51,+16.41]$ and $[+0.05,+4.78]$). Semantic removal or shuffling lowers both 0.25m point estimates. The comparisons do not uniformly exclude zero; under equal scene weighting, coordinate and wrong-scene StopSPL intervals include zero.

Correct-minus-baseline intervals are $[-4.48,+19.70]$ StopSR and $[-1.43,+4.59]$ StopSPL points. This 66-episode subset of the full 983 diagnoses memory content; it is not an independent replication. PTv3-zero passed the pre-outcome same-state gate: all 661 Ground and 661 Decision vectors recover frozen outputs exactly. This verifies sampled same-state outputs, not independent-rollout equivalence; PTv3-zero is a representation ablation, not a complete no-point baseline.

'''
changes.append({'language':'EN','reason':'Replace mechanism effect estimates, CIs and dependent interpretation','before':en[start:end],'after':new_section})
en=en[:start]+new_section+en[end:]
(EN/'root.tex').write_text(en,encoding='utf-8')

zh=(ZH/'root_zh_literal.tex').read_text(encoding='utf-8')
zh=para(zh,'令 $d_0,d_T$ 分别为',r'''令 $d_0,d_T$ 分别为初始与终止位置到最近官方目标视点的导航网格测地距离，$L$ 为基元动作产生的三维位移之和，包括初始扫描。StopSR@0.10m 为 $\mathbf1[\textsc{Stop}\wedge d_T<0.10]$，0.25m 使用类似定义；Prox 移除 \textsc{Stop} 要求。全量与机制面板报告事后补充的 StopSR/SPL@0.25m，要求执行 \textsc{Stop} 且 $d_T\leq0.25$；两者均无边界回合。记 $\eta=d_0/\max(d_0,L)$，则 SPL 为成功指示量乘以 $\eta$，SoftSPL 为 $\max(0,1-d_T/d_0)\eta$。数值与差值按回合加权。以固定种子做 100,000 次场景 bootstrap：全量与机制面板重采样 36 个场景，保留场景内全部配对回合并按回合加权；主要与诊断面板对场景均值差等权重采样。区间未作多重比较校正。策略选择航点；GreedyGeodesicFollower 在无法访问目标坐标的情况下提供基元动作。''','ZH','Align mechanism STOP definition and bootstrap estimand')
old_caption=r'''\caption{\textbf{记忆干预检验几何、对象语义与场景特定证据。} 十个条件使用覆盖 36 个场景的相同 66 个回合。按对照目的分组；蓝色为正确重建，虚线为冻结基线，空心点为三个复本均值。Prox/ProxSPL 衡量 0.25m 内的端点接近度，不要求执行 \textsc{Stop}。数值按回合加权，各指标使用独立横轴。图中为点估计，配对差值的不确定性见正文。}'''
new_caption=r'''\caption{\textbf{记忆干预检验几何、对象语义与场景特定证据。} 十个条件使用覆盖 36 个场景的相同 66 个回合。按对照目的分组；蓝色为正确重建，虚线为冻结基线，空心点为在每个回合内先求得的三个复本均值。StopSR/StopSPL 要求在距目标视点 0.25m 内执行 \textsc{Stop}。数值按回合加权，各指标使用独立横轴。图中为点估计，配对差值的不确定性见正文。}'''
assert zh.count(old_caption)==1
zh=zh.replace(old_caption,new_caption)
start=zh.index(r'\subsection{重建记忆的哪些属性重要？}')
end=zh.index(r'\subsection{接口诊断}',start)
new_section=r'''\subsection{重建记忆的哪些属性重要？}

在要求 STOP 的评测下，正确重建的四项点估计均领先（图~\ref{fig:mechanism66}），其相对基线的 StopSR/StopSPL@0.25m 增益为 7.58/1.61 个百分点，相对 Raw RGB-D 为 7.58/1.87 个百分点。这些比较使用共享接口，未检验单独训练的原始深度系统。

坐标破坏产生 12.12 个百分点的 StopSR 差距（95\% 区间 $[+4.35,+20.63]$），以及 2.99 个百分点的 StopSPL 差距（$[+0.88,+5.28]$）。PTv3-zero 的 StopSR、StopSPL 和 SoftSPL 差距分别为 10.61、3.39 和 2.75 个百分点，对应区间为 $[+1.49,+20.00]$、$[+0.99,+6.28]$ 和 $[+0.37,+5.55]$。

正确重建超过错误场景均值 8.08 个 StopSR 百分点和 2.38 个 StopSPL 百分点（区间为 $[-0.51,+16.41]$ 和 $[+0.05,+4.78]$）。移除或打乱语义降低两项 0.25m 点估计。并非所有比较的区间都排除零；采用场景等权时，坐标破坏和错误场景均值的 StopSPL 区间均包含零。

“正确重建减基线”的区间为 $[-4.48,+19.70]$ 个 StopSR 百分点和 $[-1.43,+4.59]$ 个 StopSPL 百分点。这 66 个回合是全量 983 的子集，用于诊断记忆内容，并非独立复现。PTv3-zero 通过了结果产生前的同状态门控：全部 661 个 Ground 与 661 个 Decision 向量都精确恢复冻结输出。这验证了采样到的同状态输出，并不保证独立 rollout 等价；PTv3-zero 是表示消融，不能替代完整无点云基线。

'''
changes.append({'language':'ZH','reason':'Replace mechanism effect estimates, CIs and dependent interpretation','before':zh[start:end],'after':new_section})
zh=zh[:start]+new_section+zh[end:]
(ZH/'root_zh_literal.tex').write_text(zh,encoding='utf-8')

generator=EN/'figure_source/draw_figures.py'
s=generator.read_text(encoding='utf-8')
assert "'Prox (%)'" in s and "'ProxSPL (%)'" in s
s=s.replace("'Prox (%)'","'StopSR (%)'").replace("'ProxSPL (%)'","'StopSPL (%)'")
s=s.replace("parser=argparse.ArgumentParser();parser.add_argument('--round',required=True);args=parser.parse_args()", "parser=argparse.ArgumentParser();parser.add_argument('--round',required=True)\n    parser.add_argument('--figure',choices=['all','navigation','mechanism'],default='all');args=parser.parse_args()")
s=s.replace('for fn in [navigation,mechanism]:',"for fn in ([navigation,mechanism] if args.figure=='all' else [navigation] if args.figure=='navigation' else [mechanism]):")
generator.write_text(s,encoding='utf-8')
for folder,stem in [(EN,'root'),(ZH,'root_zh_literal')]:
    old=(UPDATE/'before'/folder.name/(stem+'.tex')).read_text(encoding='utf-8')
    new=(folder/(stem+'.tex')).read_text(encoding='utf-8')
    (UPDATE/(folder.name+'_source_diff.patch')).write_text(''.join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),fromfile='v030-before/'+stem+'.tex',tofile='v030-stop025/'+stem+'.tex')),encoding='utf-8')
(UPDATE/'text_changes.json').write_text(json.dumps(changes,ensure_ascii=False,indent=2),encoding='utf-8')
(UPDATE/'changed_figure_values.json').write_text(json.dumps(changed,indent=2),encoding='utf-8')
print('STOP data, definitions, both mechanism sections and figure generator updated; pre-update release backed up.')
