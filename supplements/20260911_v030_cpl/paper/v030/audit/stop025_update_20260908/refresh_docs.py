from pathlib import Path
import json, difflib

U=Path(__file__).resolve().parent
EN=U.parents[1]
ZH=EN.parent/'v030_zh_literal_review'

def insert_after_title(p, text):
    s=p.read_text(encoding='utf-8')
    assert text not in s
    title,rest=s.split('\n',1)
    p.write_text(title+'\n\n'+text+'\n'+rest,encoding='utf-8')

insert_after_title(EN/'CHANGES_v030.md',
    '> **当前覆盖更新（2026-09-08）：** 图4及机制正文已按重算报告第7节改为STOP必需口径。最新改动见 [STOP覆盖更新说明](STOP_UPDATE_20260908.md)。以下记录是首次v030相对v029的历史修订说明，其中图4使用Prox/ProxSPL、44个数值全部不变及旧区间的描述已由本次更新取代；当前验收JSON对应覆盖后的文件。')
insert_after_title(EN/'README.md',
    '**Latest revision, 2026-09-08:** Figure 4 and its mechanism analysis now require STOP at 0.25m, using the supplied reanalysis and matched episode-weighted scene-cluster intervals. Only PTv3-zero changes two plot values (36.36% StopSR; 8.72% StopSPL). See [STOP update](STOP_UPDATE_20260908.md). `audit/mechanism_provenance/` preserves the historical endpoint audit; current evidence is in `audit/stop025_update_20260908/`.')
insert_after_title(ZH/'README.md',
    '**2026-09-08覆盖更新：** 图4及机制正文已同步采用STOP必需口径。PTv3-zero的StopSR为36.36%、StopSPL为8.72%；相关配对区间和解释一并更新。详见 [最新覆盖说明](../v030/STOP_UPDATE_20260908.md)。')
insert_after_title(EN/'logs/5_review.io.md',
    '> Revision notice: the two-round review below documents the initial v030 release. The later user-requested STOP reanalysis supersedes its R6 endpoint-label disposition and unchanged-44-values statement. Current Figure 4 uses StopSR/StopSPL; 42 values remain unchanged and two PTv3-zero values change. Updated evidence and targeted checks are recorded in `STOP_UPDATE_20260908.md` and `audit/stop025_update_20260908/`; no new whole-paper agent review is claimed for this data update.')
insert_after_title(EN/'audit/mechanism_provenance/README.md',
    '> Historical endpoint audit. Preserved for provenance; these non-STOP values and equal-scene intervals no longer supply the current Figure 4. The 2026-09-08 STOP-required analysis in `../stop025_update_20260908/analysis_stop025.json` is authoritative for the overwritten v030.')

p=EN/'IMPLEMENTATION_CHECKS.md'
s=p.read_text(encoding='utf-8')
old='- 机制面板：十条件最终审计均注明端点0.25m指标 `requires_stop:false`。因此图4使用 Prox/ProxSPL；320及983的STOP-aware表格保持原数值。完整证据和660条可追溯审计记录见 [机制口径审计](audit/mechanism_provenance/README.md)。\n- 机制66的点估计按回合加权；原CI对36个场景均值等权重采样。坐标对照的12.12 pp与11.11 pp分别对应这两种估计对象，后者CI为[1.39,20.83]。所有9组Prox区间均逐值复现；缺失的场景加权SPL点估计未被推算。'
new='- 机制面板：历史审计使用不要求STOP的端点指标。2026-09-08补充报告已从原始记录按 `stop_called AND final_dtg_m <= 0.25` 重算；当前图4使用 StopSR/StopSPL，PTv3-zero改为36.36%和8.72%。其他9组及全部SoftSPL/DTG均值不变；320及983表格保持原数值。新报告核验660条显式STOP布尔值均与动作轨迹一致，本次论文更新使用本地已审计摘要。\n- 当前机制点估计及正文区间统一为按回合加权的配对场景聚类估计，100,000次，seed=2026090801。坐标StopSR差12.12 pp的匹配CI为[4.35,20.63]，PTv3-zero的StopSR差10.61 pp、StopSPL差3.39 pp；错误场景复本先在同一回合内求均值。场景等权敏感性结果保存在 [新统计JSON](audit/stop025_update_20260908/analysis_stop025.json)；[旧端点审计](audit/mechanism_provenance/README.md)只作历史溯源。'
assert old in s
p.write_text(s.replace(old,new),encoding='utf-8')

p=EN/'audit/figure_brief_and_style.json'
d=json.loads(p.read_text(encoding='utf-8'))
d['scope']='Update existing Figure 4 measurements and labels to STOP-required reanalysis; preserve Figure 1/2/3 assets and Figure 4 styling.'
d['mechanism_comparison']['metric_definition']='StopSR/StopSPL at final DTG <=0.25m require STOP. SoftSPL and DTG unchanged.'
d['mechanism_comparison']['facts_source']='results.facts.json, objectnav_mechanism_66_complete; source analysis_stop025.json, 2026-09-08 report Section 7'
d['mechanism_comparison']['uncertainty']='Episode-weighted paired scene-cluster intervals in text; no per-group error bars invented.'
p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

for folder,stem in [(EN,'root'),(ZH,'root_zh_literal')]:
    old=(U/'before'/folder.name/(stem+'.tex')).read_text(encoding='utf-8')
    new=(folder/(stem+'.tex')).read_text(encoding='utf-8')
    (U/(folder.name+'_source_diff.patch')).write_text(''.join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),fromfile='v030-before/'+stem+'.tex',tofile='v030-stop025/'+stem+'.tex')),encoding='utf-8')
print('Current release notes synced; initial v030 endpoint audits explicitly labeled historical.')
