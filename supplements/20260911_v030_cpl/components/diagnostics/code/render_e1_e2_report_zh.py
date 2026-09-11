#!/usr/bin/env python3
"""Render an auditable Chinese E1/E2 report from frozen analysis artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


METRICS = (
    ("sr_010_stop_strict", "STOP-SR@0.10", "percent"),
    ("spl_010_stop_strict", "STOP-SPL@0.10", "percent"),
    ("stop_sr_025_strict", "STOP-SR@0.25（Habitat `<`）", "percent"),
    ("stop_spl_025_strict", "STOP-SPL@0.25（Habitat `<`）", "percent"),
    ("stop_sr_025_mtu3d_leq", "STOP-SR@0.25（MTU3D `<=`）", "percent"),
    ("stop_spl_025_mtu3d_leq", "STOP-SPL@0.25（MTU3D `<=`）", "percent"),
    ("prox_025_leq", "Prox@0.25（无 STOP）", "percent"),
    ("prox_spl_025_leq", "ProxSPL@0.25（无 STOP）", "percent"),
    ("soft_spl", "SoftSPL", "percent"),
    ("final_dtg_m", "最终 DTG（m）", "distance"),
    ("stop_call_rate", "STOP 调用率", "percent"),
)


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def value(number: float | int | None, kind: str, *, delta: bool = False) -> str:
    if number is None:
        return "—"
    number = float(number)
    if kind == "percent":
        return f"{number * 100:+.4f} pp" if delta else f"{number * 100:.4f}%"
    return f"{number:+.6f}" if delta else f"{number:.6f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--chain-audit", type=Path, required=True)
    parser.add_argument("--video-audit", type=Path, required=True)
    parser.add_argument("--zplusm-summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    analysis = load(args.analysis)
    chain = load(args.chain_audit)
    video = load(args.video_audit)
    zplusm = load(args.zplusm_summary)
    experiment = str(analysis["experiment"])
    title = {
        "e1_no_v183": "E1：移除 v183 active-class arbiter 单变量消融",
        "e2_every_observation": "E2：every-observation 地图提交单变量消融",
    }[experiment]
    treatment_name = {
        "e1_no_v183": "移除 v183",
        "e2_every_observation": "every_observation",
    }[experiment]
    control = analysis["summaries"]["immutable_v187_correct"]
    treatment = analysis["summaries"]["treatment"]
    benefit = analysis["comparison"]["episode_weighted_benefit"]
    scene = analysis["comparison"]["scene_equal_weight"]
    directions = analysis["comparison"]["episode_direction"]

    lines = [
        f"# {title}",
        "",
        f"完整性状态：`{analysis['status']}`。本报告由冻结 `analysis.json` 自动生成，",
        "不依据结果方向筛选样本、阈值或指标。对照是同一冻结 selection 上的 immutable v187 correct。",
        "",
        "## 协议与范围",
        "",
        f"- episode：{analysis['scope']['episode_count']}；场景：{analysis['scope']['scene_count']}。",
        f"- bootstrap：{analysis['scope']['bootstrap_samples']} 次，按场景等权重。",
        f"- treatment：`{treatment_name}`；control：`{analysis['scope']['control']}`。",
        f"- chain audit：`{chain.get('passed', chain.get('status'))}`；video audit：`{video.get('passed', video.get('status'))}`。",
        "",
        "## 导航结果",
        "",
        "差值列统一写成 benefit：高者优指标为 treatment-control，最终 DTG 为 control-treatment，因此正值始终表示 treatment 更好。",
        "",
        "| 指标 | immutable v187 correct | treatment | benefit（正=更好） | 场景等权 benefit 95% CI | rescue / harm / tie |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, label, kind in METRICS:
        ci = scene[key]["ci95"]
        direction = directions[key]
        ci_text = f"[{value(ci[0], kind, delta=True)}, {value(ci[1], kind, delta=True)}]"
        lines.append(
            f"| {label} | {value(control[key], kind)} | {value(treatment[key], kind)} "
            f"| {value(benefit[key], kind, delta=True)} | {ci_text} "
            f"| {direction['rescue_or_better']} / {direction['harm_or_worse']} / {direction['ties']} |"
        )

    mechanism = analysis["mechanism"]
    control_mechanism = analysis["control_mechanism"]
    mechanism_keys = (
        ("decision_count", "决策数"),
        ("point_branch_active_decisions", "点分支激活决策"),
        ("point_changed_decision_argmax", "点分支改变 argmax"),
        ("v183_audit_present_decisions", "v183 审计存在决策"),
        ("v183_accept_point_branch_decisions", "v183 接受点分支"),
        ("v183_reject_point_branch_decisions", "v183 拒绝点分支"),
        ("navigation_action_count", "导航动作数"),
        ("update_request_count", "重建更新请求数"),
        ("state_advance_request_count", "仅推进状态请求数"),
        ("map_commit_count", "地图提交数"),
        ("rotation_only_commit_count", "纯旋转地图提交数"),
    )
    lines.extend(
        [
            "",
            "## 机制计数",
            "",
            "| 计数 | immutable v187 correct | treatment |",
            "|---|---:|---:|",
        ]
    )
    for key, label in mechanism_keys:
        lines.append(f"| {label} | {control_mechanism.get(key, '—')} | {mechanism.get(key, '—')} |")

    zplusm_summary = zplusm.get("summary") if isinstance(zplusm.get("summary"), dict) else zplusm
    lines.extend(
        [
            "",
            "## 完整性门与解释边界",
            "",
            *[f"- `{key}`：`{passed}`。" for key, passed in analysis["gates"].items()],
            f"- ZPlusM 汇总文件：`{args.zplusm_summary.name}`；顶层字段：{', '.join(sorted(zplusm_summary))}。",
            "- E1 只能回答 active-class arbiter 的移除效应；E2 只能回答地图提交 schedule 的效应，不能写成移除了全部 transaction。",
            "- 指标方向无论正负都必须保留；smoke 不作为性能证据。",
            "",
            "## 文件溯源",
            "",
            f"- 分析：`{args.analysis}`",
            f"- 链路审计：`{args.chain_audit}`",
            f"- 视频审计：`{args.video_audit}`",
            f"- ZPlusM 运行汇总：`{args.zplusm_summary}`",
            "",
        ]
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
