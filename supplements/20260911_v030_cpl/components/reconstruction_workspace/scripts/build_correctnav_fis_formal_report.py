#!/usr/bin/env python3
"""Render the frozen G0/G1/G2/G3 summary into a lightweight final report.

Large JSONL traces and MP4 files remain remote.  The delivery manifest records
their immutable JSONL hashes and a deterministic nonempty-video inventory so
the local handoff can stay lightweight without weakening provenance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping


SEEDS = (42, 123, 777)
GROUPS = ("g0", "g1", "g2", "g3")
PRIMARY_METRICS = (
    "sr",
    "spl",
    "ne",
    "os",
    "ndtw",
    "sdtw",
    "collision_episode_rate",
    "collision_per_step_rate",
    "mean_steps",
    "action_override_rate",
)
EFFICIENCY_METRICS = (
    "action_override_rate",
    "slow_refresh_ratio",
    "mean_policy_inference_seconds",
    "mean_end_to_end_step_seconds",
    "mean_point_refresh_seconds",
    "episode_throughput_per_second",
    "max_main_cuda_memory_allocated_mib",
    "max_point_cuda_memory_allocated_mib",
)


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_record(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    if not resolved.is_file() or resolved.stat().st_size <= 0:
        raise FileNotFoundError(f"required nonempty artifact is missing: {resolved}")
    return {
        "path": str(resolved),
        "bytes": resolved.stat().st_size,
        "sha256": file_sha(resolved),
    }


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def atomic_json(path: Path, payload: Any) -> None:
    atomic_text(
        path,
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
    )


def fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "N/A"
    return f"{float(value):.{digits}f}"


def escape_cell(value: Any, *, limit: int | None = None) -> str:
    text = str(value).replace("|", "\\|").replace("\r", " ").replace("\n", " ")
    if limit is not None and len(text) > limit:
        text = text[: limit - 1] + "…"
    return text


def table(headers: Iterable[str], rows: Iterable[Iterable[Any]]) -> list[str]:
    header = [str(value) for value in headers]
    body = [[escape_cell(value) for value in row] for row in rows]
    return [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
        *("| " + " | ".join(row) + " |" for row in body),
    ]


def source_jsonl_records(summary: Mapping[str, Any]) -> dict[str, list[dict[str, Any]]]:
    result: dict[str, list[dict[str, Any]]] = {}
    for label, paths in sorted(summary["source_jsonl"].items()):
        result[label] = [file_record(Path(path)) for path in paths]
    return result


def video_inventory(summary: Mapping[str, Any]) -> dict[str, Any]:
    expected = int(summary["episode_count_per_group"])
    inventories: dict[str, Any] = {}
    aggregate = hashlib.sha256()
    total_count = total_bytes = 0
    for label, paths in sorted(summary["source_jsonl"].items()):
        trial_roots = {Path(path).resolve().parent.parent for path in paths}
        if len(trial_roots) != 1:
            raise RuntimeError(f"{label} JSONL files do not share one trial root")
        trial_root = trial_roots.pop()
        videos = sorted((trial_root / "videos").rglob("*.mp4"))
        if len(videos) != expected:
            raise RuntimeError(
                f"{label} video count {len(videos)} != expected {expected}"
            )
        sizes = [path.stat().st_size for path in videos]
        if not sizes or min(sizes) <= 0:
            raise RuntimeError(f"{label} contains an empty formal video")
        recorded_videos: list[Path] = []
        for jsonl_path in paths:
            with Path(jsonl_path).open("r", encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, start=1):
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    if record.get("status") != "complete":
                        continue
                    video_path = record.get("video_path")
                    if not video_path:
                        raise RuntimeError(
                            f"{label} JSONL has no video path: "
                            f"{jsonl_path}:{line_number}"
                        )
                    recorded_videos.append(Path(str(video_path)).resolve())
        recorded_set = set(recorded_videos)
        on_disk_set = {path.resolve() for path in videos}
        if (
            len(recorded_videos) != expected
            or len(recorded_set) != expected
            or recorded_set != on_disk_set
        ):
            raise RuntimeError(
                f"{label} JSONL video paths are not a one-to-one match "
                "for the formal MP4 inventory"
            )
        recorded_relatives = sorted(
            path.relative_to(trial_root).as_posix() for path in recorded_set
        )
        recorded_path_digest = hashlib.sha256(
            ("\n".join(recorded_relatives) + "\n").encode("utf-8")
        ).hexdigest()
        metadata = hashlib.sha256()
        for path, size in zip(videos, sizes):
            relative = path.relative_to(trial_root).as_posix()
            row = f"{label}\0{relative}\0{size}\n".encode("utf-8")
            metadata.update(row)
            aggregate.update(row)
        inventories[label] = {
            "trial_root": str(trial_root),
            "video_count": len(videos),
            "recorded_video_count": len(recorded_videos),
            "total_bytes": sum(sizes),
            "minimum_bytes": min(sizes),
            "maximum_bytes": max(sizes),
            "path_and_size_inventory_sha256": metadata.hexdigest(),
            "recorded_video_path_set_sha256": recorded_path_digest,
            "content_location": "remote_only",
        }
        total_count += len(videos)
        total_bytes += sum(sizes)
    expected_total = expected * len(summary["source_jsonl"])
    if total_count != expected_total:
        raise RuntimeError(f"formal video total {total_count} != {expected_total}")
    return {
        "all_nonempty": True,
        "trial_count": len(inventories),
        "video_count": total_count,
        "total_bytes": total_bytes,
        "path_and_size_inventory_sha256": aggregate.hexdigest(),
        "trials": inventories,
    }


def val_seen_baseline_record(
    path: Path,
    *,
    group_label: str,
    policy_mode: str,
    expected_episodes: int,
) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if (
        payload.get("schema")
        != "nav3r-correctnav-fis-evaluation-group-summary/v1"
        or payload.get("status") != "complete"
        or payload.get("split") != "val_seen"
        or payload.get("val_unseen_loaded") is not False
        or payload.get("group_label") != group_label
        or payload.get("policy_mode") != policy_mode
        or int(payload.get("model_seed", -1)) != 42
        or int(payload.get("evaluation_seed", -1)) != 42
        or int(payload.get("episode_count", -1)) != expected_episodes
        or float(payload.get("invalid_action_rate", 1.0)) != 0.0
    ):
        raise RuntimeError(f"val_seen baseline summary is invalid: {path.resolve()}")
    metrics = payload.get("metrics", {})
    if not set(PRIMARY_METRICS).issubset(metrics):
        raise RuntimeError(f"val_seen baseline metrics are incomplete: {path.resolve()}")
    protocol = payload.get("evaluation_protocol_audit", {})
    if protocol.get("status") != "passed":
        raise RuntimeError(f"val_seen baseline protocol audit failed: {path.resolve()}")
    runtime_profile = payload.get("policy_runtime_profile_audit", {})
    if runtime_profile.get("status") != "passed":
        raise RuntimeError(
            f"val_seen baseline runtime profile audit failed: {path.resolve()}"
        )
    return {
        "summary": file_record(path),
        "group_label": group_label,
        "policy_mode": policy_mode,
        "episode_count": expected_episodes,
        "model_seed": 42,
        "evaluation_seed": 42,
        "metrics": {name: metrics[name] for name in PRIMARY_METRICS},
        "protocol": protocol,
        "runtime_profile": runtime_profile,
    }


def build_markdown(summary: Mapping[str, Any], manifest: Mapping[str, Any]) -> str:
    mean = summary["arithmetic_mean_metrics"]
    std = summary["sample_standard_deviation_metrics"]
    lines = [
        "# Nav3R Fast-in-Slow + CorrectNav R2R-CE 正式实验报告",
        "",
        f"- 正式判定：`{summary['status']}`",
        f"- 严格配对：`{summary['strictly_paired']}`",
        f"- 每组 episode：`{summary['episode_count_per_group']}`",
        f"- 固定种子：`{', '.join(str(seed) for seed in summary['seeds'])}`",
        f"- 冻结配置 SHA256：`{summary['frozen_config']['sha256']}`",
        f"- 正式视频：`{manifest['formal_videos']['video_count']}` 个，全部非空且仅保留远程",
        "",
        "## val_seen RGB 基线复现与严格配对基线",
        "",
    ]
    lines.extend(
        table(
            (
                "基线", "策略", "episode", "实际 attention",
                "公开参考 attention", *PRIMARY_METRICS,
            ),
            (
                (
                    label,
                    record["policy_mode"],
                    record["episode_count"],
                    record["protocol"]["attention_implementation"],
                    record["protocol"][
                        "official_reference_attention_implementation"
                    ],
                    *(fmt(record["metrics"][metric]) for metric in PRIMARY_METRICS),
                )
                for label, record in manifest["val_seen_rgb_baselines"].items()
            ),
        )
    )
    lines.extend(
        [
            "",
            "`RGB_OFFICIAL4` 复现公开 CorrectNav 的数据、prompt、帧采样、混合精度和四步执行入口；固定远程环境未安装 `flash_attn`，因此实际 attention 后端为已声明并审计的 SDPA，而公开参考入口默认 `flash_attention_2`。`G0` 是与正式 Fast-in-Slow 2×2 完全同协议的单步重规划 RGB-only 基线。二者用途不同，不互相冒充。",
            "",
        "## 三种子算术平均",
        "",
        "G0/G1 是各执行一次的确定性共享基线（模型 seed=42），为严格配对而复用到三个 FIS seed 面板；只有 G2/G3 分别以 42、123、777 独立训练。因而 G0/G1 的三行及零标准差不是三次独立基线运行。",
        "",
        ]
    )
    lines.extend(
        table(
            ("组别", *PRIMARY_METRICS),
            (
                (
                    group.upper(),
                    *(
                        f"{fmt(mean[group][metric])} ± {fmt(std[group][metric])}"
                        for metric in PRIMARY_METRICS
                    ),
                )
                for group in GROUPS
            ),
        )
    )
    lines.extend(["", "## G2/G3 PEFT projector 加载后运行时复核", ""])
    lines.extend(
        table(
            ("trial", "状态", "trace", "vision dtype", "RGB input dtype"),
            (
                (
                    label,
                    audit["status"],
                    audit["trace_count"],
                    audit["vision_dtype"],
                    audit["input_dtype"],
                )
                for label, audit in summary[
                    "fis_peft_rgb_runtime_alignment"
                ].items()
            ),
        )
    )
    lines.extend(["", "## 单种子结果", ""])
    rows = []
    for seed in SEEDS:
        for group in GROUPS:
            values = summary["per_seed_metrics"][str(seed)][group]
            rows.append((seed, group.upper(), *(fmt(values[name]) for name in PRIMARY_METRICS)))
    lines.extend(table(("seed", "组别", *PRIMARY_METRICS), rows))

    lines.extend(["", "## 三种子均值的 95% Student-t 置信区间", ""])
    ci95 = summary["arithmetic_mean_95pct_confidence_intervals"]
    lines.extend(
        table(
            ("组别", "指标", "下界", "上界"),
            (
                (
                    group.upper(),
                    metric,
                    fmt(ci95[group][metric]["low"]),
                    fmt(ci95[group][metric]["high"]),
                )
                for group in GROUPS
                for metric in PRIMARY_METRICS
            ),
        )
    )

    lines.extend(["", "## 严格 2×2 归因（算术平均）", ""])
    effects = summary["arithmetic_mean_effects"]
    lines.extend(
        table(
            (
                "归因", "SR", "SPL", "NE", "OS", "nDTW", "SDTW",
                "碰撞 episode 率", "安全门改写率",
            ),
            (
                (
                    label,
                    fmt(values["sr"]),
                    fmt(values["spl"]),
                    fmt(values["ne"]),
                    fmt(values["os"]),
                    fmt(values["ndtw"]),
                    fmt(values["sdtw"]),
                    fmt(values["collision_episode_rate"]),
                    fmt(values["action_override_rate"]),
                )
                for label, values in effects.items()
            ),
        )
    )

    lines.extend(["", "## 配对动作差异", ""])
    action_rows = []
    for seed in SEEDS:
        for comparison, values in summary["action_differences"][str(seed)].items():
            action_rows.append(
                (
                    seed,
                    comparison,
                    values["paired_episodes_with_any_raw_action_difference"],
                    fmt(values["paired_episode_difference_rate"]),
                    values["aligned_steps_compared"],
                    values["aligned_raw_action_differences"],
                    fmt(values["aligned_raw_action_difference_rate"]),
                    values["total_trace_length_difference"],
                )
            )
    lines.extend(
        table(
            (
                "seed",
                "比较",
                "有差异 episode",
                "episode 差异率",
                "对齐步数",
                "动作差异步数",
                "动作差异率",
                "轨迹长度差",
            ),
            action_rows,
        )
    )
    lines.extend(
        [
            "",
            "## 逐样本 action diff 证据",
            "",
            "完整逐 episode 行保存在轻量 `formal_summary.json`；每行记录配对身份、动作差异计数、轨迹长度差和差异动作对计数。下表给出覆盖数与规范化 SHA256。",
            "",
        ]
    )
    per_episode_rows = summary["paired_episode_action_differences"]
    per_episode_digests = summary[
        "paired_episode_action_difference_sha256"
    ]
    lines.extend(
        table(
            ("seed", "比较", "episode 行", "有差异 episode", "SHA256"),
            (
                (
                    seed,
                    comparison,
                    len(rows),
                    sum(
                        int(row["any_action_or_length_difference"])
                        for row in rows
                    ),
                    per_episode_digests[str(seed)][comparison],
                )
                for seed in SEEDS
                for comparison, rows in per_episode_rows[str(seed)].items()
            ),
        )
    )

    lines.extend(["", "## 验收门", ""])
    lines.extend(
        table(
            ("门", "通过"),
            ((name, "是" if passed else "否") for name, passed in summary["acceptance_gates"].items()),
        )
    )
    lines.extend(["", "## 正式评估协议证明", ""])
    lines.extend(
        table(
            ("trial", "状态", "split", "策略", "组别", "模型 seed", "评估 seed", "分片"),
            (
                (
                    label,
                    audit["status"],
                    audit["split"],
                    audit["policy_mode"],
                    audit["group_label"],
                    audit["model_seed"],
                    audit["evaluation_seed"],
                    len(audit["observed_shards"]),
                )
                for label, audit in summary[
                    "evaluation_protocol_attestation"
                ].items()
            ),
        )
    )
    lines.extend(["", "## 同输入重复推理机械门", ""])
    lines.extend(
        table(
            ("trial", "状态", "episode", "logit 容差", "最大观测漂移", "要求 logits"),
            (
                (
                    label,
                    audit["status"],
                    audit["episode_count"],
                    fmt(audit["max_abs_logit_drift_tolerance"], 8),
                    fmt(audit["maximum_observed_abs_logit_drift"], 8),
                    "是" if audit["logits_required"] else "否",
                )
                for label, audit in summary["inference_repeatability"].items()
            ),
        )
    )
    lines.extend(["", "## 实际 policy runtime profile", ""])
    lines.extend(
        table(
            (
                "trial", "状态", "trace", "prompt", "像素 dtype",
                "CUDA autocast", "动作解码器", "有效 max_new_tokens",
                "历史采样", "最大历史帧",
                "attention backend",
                "动作解析",
            ),
            (
                (
                    label,
                    audit["status"],
                    audit["trace_count"],
                    audit["prompt_profile"],
                    audit["pixel_values_dtype"],
                    audit["generation_cuda_autocast"],
                    audit["action_decoder"],
                    audit["effective_max_new_tokens"],
                    audit["history_sampling_profile"],
                    audit["max_history_frames"],
                    audit["attention_implementation"],
                    audit["action_parser_profile"],
                )
                for label, audit in summary["policy_runtime_profile"].items()
            ),
        )
    )
    lines.extend(["", "## 四组共享 CorrectNav RGB 运行时口径", ""])
    lines.extend(
        table(
            ("trial", "状态", "trace", "vision dtype", "RGB input dtype"),
            (
                (
                    label,
                    audit["status"],
                    audit["trace_count"],
                    audit["vision_dtype"],
                    audit["input_dtype"],
                )
                for label, audit in summary[
                    "shared_correctnav_rgb_runtime_alignment"
                ].items()
            ),
        )
    )
    if summary["status"] != "accepted":
        lines.extend(
            [
                "",
                "> 该冻结面板未通过预声明主门，结论只能标记为 `needs_optimization`；不得根据本次 val_unseen 结果在同一口径上调参或重跑。",
            ]
        )

    lines.extend(["", "## 效率与资源（三种子 G3 平均 ± 样本标准差）", ""])
    lines.extend(
        table(
            ("指标", "G3"),
            (
                (metric, f"{fmt(mean['g3'][metric])} ± {fmt(std['g3'][metric])}")
                for metric in EFFICIENCY_METRICS
            ),
        )
    )

    lines.extend(["", "## G3 失败样本（每种子最多 20 个，按 NE/碰撞排序）", ""])
    for seed in SEEDS:
        lines.extend([f"### seed {seed}", ""])
        failures = summary["failure_samples_g3"][str(seed)]
        if not failures:
            lines.append("无失败样本。")
        else:
            lines.extend(
                table(
                    ("episode", "scene", "NE", "OS", "SPL", "nDTW", "SDTW", "steps", "碰撞", "指令", "远程视频"),
                    (
                        (
                            row["episode_id"],
                            row["scene_id"],
                            fmt(row["ne"]),
                            fmt(row["os"]),
                            fmt(row["spl"]),
                            fmt(row["ndtw"]),
                            fmt(row["sdtw"]),
                            row["steps"],
                            row["collisions"],
                            escape_cell(row["instruction"], limit=120),
                            row.get("video_path") or "N/A",
                        )
                        for row in failures
                    ),
                )
            )
        lines.append("")

    lines.extend(
        [
            "## 交付与边界",
            "",
            "- 本报告仅汇总新方案冻结后的正式结果，不复用 smoke 或旧 Nav3R 指标。",
            "- 模型、数据、特征 cache、逐 episode JSONL 和 MP4 保留在远程机。",
            "- 本地只同步代码、本 Markdown、正式 JSON/CSV、状态与轻量清单。",
            f"- 轻量交付清单 schema：`{manifest['schema']}`。",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary-json", type=Path, required=True)
    parser.add_argument("--metrics-csv", type=Path, required=True)
    parser.add_argument("--frozen-config", type=Path, required=True)
    parser.add_argument("--asset-audit", type=Path, required=True)
    parser.add_argument("--asset-preflight", type=Path, required=True)
    parser.add_argument("--official4-val-seen-summary", type=Path, required=True)
    parser.add_argument("--g0-val-seen-summary", type=Path, required=True)
    parser.add_argument("--expected-episodes", type=int, default=1839)
    parser.add_argument("--expected-val-seen-episodes", type=int, default=778)
    parser.add_argument("--output-markdown", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = json.loads(args.summary_json.read_text(encoding="utf-8"))
    if (
        summary.get("schema") != "nav3r-correctnav-fis-multiseed-formal-summary/v1"
        or summary.get("status") not in {"accepted", "needs_optimization"}
        or summary.get("strictly_paired") is not True
        or int(summary.get("episode_count_per_group", -1)) != args.expected_episodes
        or summary.get("seeds") != [42, 123, 777]
        or int(summary.get("evaluation_seed", -1)) != 42
        or summary.get("acceptance_gates", {}).get("all_formal_videos_nonempty") is not True
    ):
        raise RuntimeError("formal summary does not satisfy the frozen reporting contract")
    frozen = file_record(args.frozen_config)
    if summary.get("frozen_config", {}).get("sha256") != frozen["sha256"]:
        raise RuntimeError("formal summary and requested frozen configuration differ")
    preflight_payload = json.loads(args.asset_preflight.read_text(encoding="utf-8"))
    if (
        preflight_payload.get("status") != "complete"
        or preflight_payload.get("comparison", {}).get("status") != "exact_match"
    ):
        raise RuntimeError("formal asset preflight did not exactly match the freeze audit")

    manifest = {
        "schema": "nav3r-correctnav-fis-lightweight-formal-delivery/v1",
        "status": "complete",
        "formal_decision": summary["status"],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "local_sync_policy": "code and lightweight JSON/CSV/Markdown/manifests only",
        "remote_only": ["models", "datasets", "feature caches", "episode JSONL traces", "MP4 videos"],
        "artifacts": {
            "formal_summary": file_record(args.summary_json),
            "formal_metrics_csv": file_record(args.metrics_csv),
            "frozen_config": frozen,
            "asset_audit_before_freeze": file_record(args.asset_audit),
            "formal_asset_preflight": file_record(args.asset_preflight),
        },
        "source_jsonl": source_jsonl_records(summary),
        "formal_videos": video_inventory(summary),
        "val_seen_rgb_baselines": {
            "RGB_OFFICIAL4": val_seen_baseline_record(
                args.official4_val_seen_summary,
                group_label="RGB_OFFICIAL4",
                policy_mode="official4",
                expected_episodes=args.expected_val_seen_episodes,
            ),
            "G0": val_seen_baseline_record(
                args.g0_val_seen_summary,
                group_label="G0",
                policy_mode="single1",
                expected_episodes=args.expected_val_seen_episodes,
            ),
        },
    }
    markdown = build_markdown(summary, manifest)
    atomic_text(args.output_markdown, markdown)
    manifest["artifacts"]["formal_report_markdown"] = file_record(args.output_markdown)
    output_manifest = args.output_manifest.resolve()
    if output_manifest.exists():
        existing = json.loads(output_manifest.read_text(encoding="utf-8"))
        comparable = dict(existing)
        comparable.pop("created_at", None)
        expected = dict(manifest)
        expected.pop("created_at", None)
        if comparable != expected:
            raise FileExistsError(f"delivery manifest already exists with different content: {output_manifest}")
        return
    atomic_json(output_manifest, manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
