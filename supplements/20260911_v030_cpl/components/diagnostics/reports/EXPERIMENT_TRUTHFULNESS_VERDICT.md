# Experiment Truthfulness Verdict

最终判定：**TRACEABLE_WITH_MINOR_GAPS**

## 判定依据

- 所有主结果均来自机器 JSON，不从聊天记录或手工表倒推；
- 恢复版本的正式分析已在原始远程数据上重放，并与归档 JSON 字节级一致；
- E0/E1 的 selection、输入 SHA、公式、配对、bootstrap 和远程原始资产可追溯；
- 负结果 E1 和 E2 r2 完整保留；失败的 E2 r1 明确禁止性能解释且未并入 r2；未运行的 E3b/E4 没有填充结果；
- 在线只使用 seed123 的事实被明确披露；v191 非 scene-pristine 的边界被明确披露；
- 延迟代价与性能收益同时披露。

## Minor gaps

1. E3 peak-memory、E4 smoke/formal 尚未完成；E2 clean 66-episode r2 和 E3 latency 已完成；
2. 尚未在全新第三方环境执行一次端到端 clean-room 复现；
3. v191 新 320 episode 仍来自同 14 个场景；
4. 在线随机种子方差尚无多种子闭环结果。

这些缺口不否定已完成结果，但限制论文可用主张的外延。
