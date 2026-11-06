from __future__ import annotations

import argparse
import json
from pathlib import Path


PRIMARY_METRICS = (
    ("raw_acc", "Raw Accuracy", "越低越好"),
    ("raw_comp", "Raw Completeness", "越低越好"),
    ("raw_nc", "Raw Normal Consistency", "越高越好"),
)
CONSISTENCY_METRICS = (
    ("trajectory_ate_sim3", "轨迹 ATE（Sim3）"),
    ("trajectory_rpe_translation", "相对位姿平移误差"),
    ("trajectory_rpe_rotation_deg", "相对位姿旋转误差（度）"),
    ("trajectory_log_scale_drift", "轨迹尺度漂移"),
    ("trajectory_global_log_scale_error", "轨迹全局尺度误差"),
    ("depth_scale_consistency", "深度尺度一致性"),
    ("depth_global_log_scale_error", "深度全局尺度误差"),
)


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _same_path(left: str | Path, right: str | Path) -> bool:
    return Path(left).resolve() == Path(right).resolve()


def _percent(value: float) -> str:
    return f"{value:+.3f}%"


def _number(value: float) -> str:
    return f"{value:.6f}"


def _require_success(
    final: dict,
    multiseed: dict,
    robustness: dict,
    multiseed_path: Path,
    robustness_path: Path,
) -> None:
    if final.get("passed_final_test_gate") is not True:
        raise ValueError("Final reconstruction gate has not passed")
    if final.get("promotion_decision") != "promote_reconstruction_candidate":
        raise ValueError("Final reconstruction candidate was not promoted")
    protocol = final.get("protocol") or {}
    if protocol.get("configuration_frozen_before_test") is not True:
        raise ValueError("Final report does not prove pre-test configuration freeze")
    if protocol.get("test_used_for_tuning") is not False:
        raise ValueError("Official test set was used for tuning")
    if multiseed.get("all_seeds_eligible") is not True:
        raise ValueError("Three-seed reconstruction result has not passed")
    if set(map(str, multiseed.get("required_seeds", []))) != {"42", "123", "777"}:
        raise ValueError("Three-seed report does not enforce seeds 42/123/777")
    if multiseed.get("test_set_used_for_selection") is not False:
        raise ValueError("Three-seed selection does not prove test-set isolation")
    if robustness.get("accepted") is not True:
        raise ValueError("Real-pose-error robustness gate has not passed")
    frozen_sources = (final.get("frozen_candidate") or {}).get("sources") or {}
    if not _same_path(frozen_sources.get("multiseed_report", ""), multiseed_path):
        raise ValueError("Final result belongs to a different multiseed report")
    if not _same_path(frozen_sources.get("robustness_report", ""), robustness_path):
        raise ValueError("Final result belongs to a different robustness report")


def _primary_table(final: dict) -> list[str]:
    baseline = final["baseline"]
    candidate = final["candidate"]
    changes = final["candidate_relative_change_percent"]
    rows = [
        "| 指标 | 基线 | 优化后 | 相对变化 | 方向 |",
        "|---|---:|---:|---:|---|",
    ]
    for key, label, direction in PRIMARY_METRICS:
        rows.append(
            f"| {label} | {_number(float(baseline[key]))} | "
            f"{_number(float(candidate[key]))} | {_percent(float(changes[key]))} | {direction} |"
        )
    return rows


def _consistency_table(final: dict) -> list[str]:
    baseline = final["baseline"]
    candidate = final["candidate"]
    changes = final["candidate_relative_change_percent"]
    rows = [
        "| 指标 | 基线 | 优化后 | 相对变化 |",
        "|---|---:|---:|---:|",
    ]
    for key, label in CONSISTENCY_METRICS:
        rows.append(
            f"| {label} | {_number(float(baseline[key]))} | "
            f"{_number(float(candidate[key]))} | {_percent(float(changes[key]))} |"
        )
    return rows


def _seed_table(multiseed: dict) -> list[str]:
    rows = [
        "| 训练种子 | Raw Accuracy | Raw Completeness | Raw NC | 几何与置信度门槛 |",
        "|---:|---:|---:|---:|---|",
    ]
    for record in sorted(multiseed["seeds"], key=lambda item: int(item["name"])):
        metrics = record["metrics"]
        rows.append(
            f"| {record['name']} | {_number(float(metrics['raw_acc']))} | "
            f"{_number(float(metrics['raw_comp']))} | {_number(float(metrics['raw_nc']))} | "
            f"{'通过' if record.get('eligible') else '未通过'} |"
        )
    return rows


def _robustness_table(robustness: dict) -> list[str]:
    acceptance_scale = float((robustness.get("policy") or {})["acceptance_scale"])
    rows = [
        "| 位姿残差倍率 | 独立随机种子数 | 通过数 | 是否为验收倍率 |",
        "|---:|---:|---:|---|",
    ]
    for scale_key, payload in sorted(
        robustness["scales"].items(), key=lambda item: float(item[0])
    ):
        records = payload["records"]
        passed = sum(bool(item.get("passed_pair_gate")) for item in records)
        scale = float(scale_key)
        rows.append(
            f"| {scale:g} | {len(records)} | {passed} | "
            f"{'是' if abs(scale - acceptance_scale) < 1e-12 else '否'} |"
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate the Chinese reconstruction optimization delivery report."
    )
    parser.add_argument("--phase-protocol", type=Path, required=True)
    parser.add_argument("--multiseed-report", type=Path, required=True)
    parser.add_argument("--robustness-report", type=Path, required=True)
    parser.add_argument("--final-test", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    phase_protocol = _load(args.phase_protocol)
    multiseed = _load(args.multiseed_report)
    robustness = _load(args.robustness_report)
    final = _load(args.final_test)
    _require_success(final, multiseed, robustness, args.multiseed_report, args.robustness_report)

    frozen = final["frozen_candidate"]
    acceptance_scale = float(robustness["policy"]["acceptance_scale"])
    reliability_policy = multiseed.get("policy") or {}
    history = []
    for name, payload in phase_protocol.items():
        if name.startswith("phase3") and isinstance(payload, dict) and payload.get("status"):
            history.append(f"- `{name}`：{payload['status']}")

    lines = [
        "# Nav3R 重建模块优化报告",
        "",
        "## 结论",
        "",
        "冻结后的重建候选已通过三种子验证、局部置信度可靠性验证、真实位姿误差鲁棒性验证，"
        "并在只使用一次的官方测试集上通过最终门槛。该候选可以作为后续项目的重建基线。",
        "",
        f"- 冻结候选：`{frozen['label']}`",
        f"- 官方测试场景数：{int(final['protocol']['scene_count'])}",
        f"- 最佳 Raw Accuracy/Completeness 改进：{float(final['best_raw_improvement']) * 100:.3f}%",
        f"- 最终决策：`{final['promotion_decision']}`",
        "",
        "## 最重要的重建指标",
        "",
        "Raw Accuracy 衡量预测点是否贴近真实表面；Raw Completeness 衡量真实表面是否被充分覆盖。"
        "二者都越低越好。Raw NC 衡量表面朝向是否一致，越高越好。",
        "",
        *_primary_table(final),
        "",
        "## 多种子长程训练",
        "",
        "三个独立随机种子必须分别通过同一套严格门槛，避免把一次偶然的好结果误认为稳定提升。",
        "",
        *_seed_table(multiseed),
        "",
        "## 全局尺度与位姿一致性",
        "",
        "这些指标检查点云看似变好时，深度尺度和相机轨迹是否同时保持可信。表中指标均越低越好。",
        "",
        *_consistency_table(final),
        "",
        "## 局部置信度融合",
        "",
        "局部置信度模块学习哪些区域更值得信任，再决定 MVSplat 几何提示应当融合多少。"
        "三种子报告要求几何门槛和可靠性门槛同时通过。",
        "",
        f"- 置信度相关性最低提升要求：{float(reliability_policy.get('minimum_correlation_improvement', 0.0)) * 100:.3f}%",
        f"- 可靠/不可靠区域误差间隔最低提升要求：{float(reliability_policy.get('minimum_gap_improvement', 0.0)):.6f}",
        "",
        "## 真实位姿误差鲁棒性",
        "",
        "位姿残差来自与验证集互斥的训练校准场景，并用多个强度和随机种子重复注入。"
        "这样可以验证方法是否只在理想相机位姿下有效。",
        "",
        *_robustness_table(robustness),
        "",
        f"验收倍率为 `{acceptance_scale:g}`，且该倍率下所有随机种子都必须通过。",
        "",
        "## 具体实现与可复现性",
        "",
        "最终候选冻结了模型权重、数据划分、评估器、尺度与位姿一致性实现、局部置信度融合、"
        "真实位姿残差及最终测试脚本的 SHA256。任何关键文件变化都会使复现校验失败。",
        "",
        f"- 权重：`{frozen['sources']['weights']}`",
        f"- 多种子报告：`{frozen['sources']['multiseed_report']}`",
        f"- 位姿鲁棒性报告：`{frozen['sources']['robustness_report']}`",
        f"- 最终测试未参与调参：`{str(final['protocol']['test_used_for_tuning']).lower()}`",
        "",
        "## 优化过程记录",
        "",
        *(history or ["- 详细阶段状态见 phase3_protocol.json。"]),
        "",
        "## 后续工作",
        "",
        "当前报告只验收重建模块。导航端到端评估应使用本报告冻结的重建候选，且不得回头利用官方测试集调参。",
        "",
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"status": "written", "output": str(args.output)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
