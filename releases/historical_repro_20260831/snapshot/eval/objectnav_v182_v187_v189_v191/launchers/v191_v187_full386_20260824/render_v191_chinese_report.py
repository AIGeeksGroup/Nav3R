#!/usr/bin/env python3
"""Render the frozen v191 analysis JSON into a deterministic Chinese report."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


SCHEMA = "nav3r-objectnav-v191-full386-analysis/v1"
METRICS = (
    "success_010m",
    "spl_010m",
    "success_025m",
    "spl_025m",
    "soft_spl",
    "final_dtg_m",
    "collision_per_action_rate",
)
LABELS = {
    "success_010m": "SR@0.10",
    "spl_010m": "SPL@0.10",
    "success_025m": "SR@0.25",
    "spl_025m": "SPL@0.25",
    "soft_spl": "SoftSPL",
    "final_dtg_m": "最终DTG/m",
    "collision_per_action_rate": "碰撞/动作",
}
CONDITIONS = ("baseline", "correct", "raw_rgbd")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def percent(value: float) -> str:
    return f"{100.0 * float(value):.2f}%"


def metric_value(metric: str, value: float) -> str:
    if metric == "final_dtg_m":
        return f"{float(value):.4f}"
    return percent(float(value))


def benefit_value(metric: str, value: float) -> str:
    if metric == "final_dtg_m":
        return f"{float(value):+.4f} m（正值代表DTG下降）"
    return f"{100.0 * float(value):+.2f} pp"


def summary_table(summaries: dict[str, Any]) -> list[str]:
    lines = [
        "| 组别 | SR@0.10 | SPL@0.10 | SR@0.25 | SPL@0.25 | SoftSPL | 最终DTG/m | 碰撞/动作 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    names = {"baseline": "MTU3D基线", "correct": "ZPlusM→PTv3", "raw_rgbd": "Raw RGB-D→PTv3"}
    for condition in CONDITIONS:
        row = summaries[condition]
        lines.append(
            "| " + names[condition] + " | "
            + " | ".join(metric_value(metric, row[metric]) for metric in METRICS)
            + " |"
        )
    return lines


def comparison_table(comparisons: dict[str, Any]) -> list[str]:
    lines = [
        "| 比较 | 指标 | 配对增益 | 场景聚类bootstrap 95% CI | 正/负/平 episode |",
        "|---|---|---:|---:|---:|",
    ]
    names = {
        "correct_vs_baseline": "正确点云－基线",
        "correct_vs_raw_rgbd": "正确点云－Raw RGB-D",
    }
    for comparison in ("correct_vs_baseline", "correct_vs_raw_rgbd"):
        payload = comparisons[comparison]
        for metric in METRICS:
            point = payload["benefit_point_estimate"][metric]
            low, high = payload["scene_cluster_bootstrap_ci95"][metric]
            direction = payload["episode_direction"][metric]
            if metric == "final_dtg_m":
                ci = f"[{low:+.4f}, {high:+.4f}] m"
            else:
                ci = f"[{100.0 * low:+.2f}, {100.0 * high:+.2f}] pp"
            lines.append(
                f"| {names[comparison]} | {LABELS[metric]} | {benefit_value(metric, point)} | "
                f"{ci} | {direction['positive']}/{direction['negative']}/{direction['ties']} |"
            )
    return lines


def render(payload: dict[str, Any], source_sha: str) -> str:
    if payload.get("schema") != SCHEMA:
        raise RuntimeError("v191 analysis schema mismatch")
    scope = payload["scope"]
    fresh = payload["primary_fresh320"]
    full = payload["combined_full386"]
    audits = payload["fresh320_audits"]
    for condition in CONDITIONS:
        for kind in ("chain", "video"):
            if audits[condition][kind].get("passed") is not True:
                raise RuntimeError(f"v191 incomplete audit: {condition}/{kind}")

    lines = [
        "# Nav3R v191：冻结 v187 的大样本 ObjectNav 复测报告",
        "",
        f"分析状态：`{payload['status']}`  ",
        f"analysis.json SHA256：`{source_sha}`",
        "",
        "## 1. 实验定位",
        "",
        "v191不是新训练或新拼接，而是冻结已选定的v187/seed123，在同一批14个HM3D",
        "未见训练场景上扩大ObjectNav评估。主要统计使用与旧66条身份完全不重叠的",
        f"fresh{scope['primary_identity_fresh_episode_count']}；full{scope['combined_full_episode_count']}仅是",
        f"immutable prior{scope['reused_frozen_episode_count']}与fresh样本的预声明描述性合并。",
        "",
        "三组使用完全相同的episode、初始扫描、动作预算、GGF和冻结MTU3D：基线不读点云；",
        "正确组使用实时ZPlusM累计点云→冻结高分辨率PTv3→候选局部第3→4层融合；",
        "Raw组用Habitat深度直接累计点云进入同一冻结融合器。所有轨迹均保存视频。",
        "",
        "## 2. fresh320主要结果",
        "",
        *summary_table(fresh["summaries"]),
        "",
        "## 3. fresh320逐episode配对比较",
        "",
        *comparison_table(fresh["comparisons"]),
        "",
        "## 4. full386描述性合并",
        "",
        *summary_table(full["summaries"]),
        "",
        "full386包含此前已经观察过结果的prior66，因此只用于稳定性描述，不能替代fresh320",
        "的主检验。其配对比较如下：",
        "",
        *comparison_table(full["comparisons"]),
        "",
        "## 5. 预注册门槛与链路审计",
        "",
    ]
    for name, passed in payload["gates"].items():
        lines.append(f"- `{name}`：{'通过' if passed else '未通过'}")
    lines += ["", "链路与视频："]
    for condition in CONDITIONS:
        chain = audits[condition]["chain"]
        video = audits[condition]["video"]
        lines.append(
            f"- {condition}：{chain['episode_count']}条链路、{video['video_count']}个视频，均通过审计。"
        )

    baseline_cmp = fresh["comparisons"]["correct_vs_baseline"]
    raw_cmp = fresh["comparisons"]["correct_vs_raw_rgbd"]
    sr_base_ci = baseline_cmp["scene_cluster_bootstrap_ci95"]["success_025m"]
    sr_raw_ci = raw_cmp["scene_cluster_bootstrap_ci95"]["success_025m"]
    lines += [
        "",
        "## 6. 结论边界",
        "",
        "v191独立回答“大样本下正确ZPlusM点云是否优于无点云基线和普通Raw RGB-D累计”。",
        "坐标、语义、PTv3-zero和三个wrong-scene控制不在本轮重复，它们由同一冻结v187的",
        "v189独立66条因果面板承担。只有把v191的大样本外部稳定性与v189的完整因果控制",
        "联合起来，才能支持ZPlusM→冻结PTv3对理解导航有帮助的结论。",
        "",
        f"fresh320 的 SR@0.25 正确－基线场景bootstrap CI为 "
        f"[{100*sr_base_ci[0]:+.2f}, {100*sr_base_ci[1]:+.2f}] pp；",
        f"正确－Raw RGB-D为 [{100*sr_raw_ci[0]:+.2f}, {100*sr_raw_ci[1]:+.2f}] pp。",
        "若区间跨零，应表述为点估计正向但场景级不确定性仍大；不得只依据预注册的最小",
        "点估计门槛宣称统计显著。",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = json.loads(args.analysis.read_text(encoding="utf-8"))
    report = render(payload, sha256(args.analysis))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(json.dumps({"status": payload["status"], "output": str(args.output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
