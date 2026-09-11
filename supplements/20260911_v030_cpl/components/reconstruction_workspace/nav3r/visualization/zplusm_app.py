from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import gradio as gr
import torch

from nav3r.visualization.app import (
    DEFAULT_NAV3R_MODEL_CONFIG,
    DEFAULT_NAV3R_WEIGHTS,
    DEFAULT_STAGE1_CFG,
    DEFAULT_STAGE1_CKPT,
    REPO_ROOT,
    _preview_uploads,
    _run_nav3r_full,
)

DEMO_VERSION = "zplusm-phase3am-seed42-step400"
DEFAULT_CORRECTNAV_ROOT = os.getenv(
    "NAV3R_CORRECTNAV_ROOT",
    "/root/userdata/Nav3R/CorrectNav/source",
)
DEFAULT_CORRECTNAV_MODEL = os.getenv(
    "NAV3R_CORRECTNAV_MODEL",
    "/root/userdata/Nav3R/CorrectNav/deploy/correctnav-checkpoint-1400-localvision",
)
EXPECTED_WEIGHTS_SHA256 = "68d306536b2652ce9f4a0f70ab59ad8aa221cd989a144147dfe1a33eecfcade1"
EXAMPLE_DIR = REPO_ROOT / "stream3r" / "examples" / "static_room"


def _resolve_repo_path(path_str: str) -> Path:
    path = Path(path_str).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path.resolve()


def _validate_zplusm_package() -> Tuple[bool, str]:
    weights_path = _resolve_repo_path(DEFAULT_NAV3R_WEIGHTS)
    config_path = _resolve_repo_path(DEFAULT_NAV3R_MODEL_CONFIG)
    stage1_ckpt = _resolve_repo_path(DEFAULT_STAGE1_CKPT)
    stage1_cfg = _resolve_repo_path(DEFAULT_STAGE1_CFG)

    missing = [
        str(path)
        for path in (weights_path, config_path, stage1_ckpt, stage1_cfg)
        if not path.exists()
    ]
    if missing:
        return False, "缺少运行文件：" + "；".join(missing)

    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        model_config = config["model"]
        if int(model_config["in_chans"]) != 6:
            raise ValueError("model.in_chans 不是 6")
        if model_config["hint_confidence_mode"] != "mask_confidence":
            raise ValueError("hint_confidence_mode 不是 mask_confidence")
        if not bool(model_config["local_hint_fusion"]):
            raise ValueError("local_hint_fusion 未启用")
        recorded_sha = str(config.get("weights_sha256", "")).lower()
        if recorded_sha != EXPECTED_WEIGHTS_SHA256:
            raise ValueError("权重清单中的 SHA256 与交付版本不一致")
    except Exception as exc:
        return False, f"zplusm 配置校验失败：{exc}"

    return True, (
        f"zplusm 已就绪｜{DEMO_VERSION}｜"
        f"权重 SHA256: {EXPECTED_WEIGHTS_SHA256[:12]}…"
    )


def _load_example() -> Tuple[List[str], List[str], str]:
    image_paths = sorted(
        str(path.resolve())
        for path in EXAMPLE_DIR.iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    )
    image_paths = image_paths[:8]
    if len(image_paths) < 2:
        return [], [], f"示例图片不足：{EXAMPLE_DIR}"
    return image_paths, image_paths, f"已载入室内示例，共 {len(image_paths)} 帧。"


def _preview_with_limit(
    uploaded_video: object,
    uploaded_files: Sequence[object],
    video_sample_fps: float,
    max_frames: int,
) -> Tuple[List[str], str]:
    frames, message = _preview_uploads(
        uploaded_video=uploaded_video,
        uploaded_files=uploaded_files,
        video_sample_fps=float(video_sample_fps),
    )
    limit = int(max_frames)
    if limit > 0 and len(frames) > limit:
        last = len(frames) - 1
        indices = [round(i * last / (limit - 1)) for i in range(limit)]
        frames = [frames[i] for i in indices]
        message += f" Demo 将均匀选取其中 {limit} 帧进行重建。"
    return frames, message


def _run_correctnav_policy(
    scene_path: Path,
    output_path: Path,
    instruction: str,
) -> Tuple[Optional[dict], str]:
    if not scene_path.exists():
        return None, "CorrectNav scene package was not generated."
    if not Path(DEFAULT_CORRECTNAV_ROOT).exists():
        return None, f"CorrectNav source not found: {DEFAULT_CORRECTNAV_ROOT}"
    if not Path(DEFAULT_CORRECTNAV_MODEL).exists():
        return None, f"CorrectNav model not found: {DEFAULT_CORRECTNAV_MODEL}"

    log_path = output_path.with_name("correctnav_inference.log")
    command = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "run_correctnav_navigation.py"),
        "--scene",
        str(scene_path),
        "--instruction",
        instruction,
        "--model-path",
        DEFAULT_CORRECTNAV_MODEL,
        "--correctnav-root",
        DEFAULT_CORRECTNAV_ROOT,
        "--output",
        str(output_path),
    ]
    environment = os.environ.copy()
    environment["HF_HUB_OFFLINE"] = "1"
    environment["TRANSFORMERS_OFFLINE"] = "1"
    environment["PYTHONPATH"] = os.pathsep.join(
        [
            str(REPO_ROOT),
            DEFAULT_CORRECTNAV_ROOT,
            environment.get("PYTHONPATH", ""),
        ]
    )
    with log_path.open("w", encoding="utf-8") as log_stream:
        completed = subprocess.run(
            command,
            cwd=str(REPO_ROOT),
            env=environment,
            stdout=log_stream,
            stderr=subprocess.STDOUT,
            timeout=600,
            check=False,
        )
    if completed.returncode:
        return (
            None,
            f"CorrectNav inference failed with exit code {completed.returncode}; "
            f"see {log_path.name}.",
        )
    return json.loads(output_path.read_text(encoding="utf-8")), ""


def _run_zplusm_demo(
    uploaded_video: object,
    uploaded_files: Sequence[object],
    video_sample_fps: float,
    max_frames: int,
    device_name: str,
    mode: str,
    conf_percentile: float,
    min_conf: float,
    max_export_points: int,
    show_cam: bool,
    stage1_pair_mode: str,
    stage1_max_pairs: int,
    min_opacity: float,
    nav_instruction: str,
    nav_goal_view: int,
) -> Tuple[
    Optional[str],
    Optional[str],
    Optional[str],
    Optional[str],
    List[str],
    str,
    str,
]:
    package_ok, package_message = _validate_zplusm_package()
    if not package_ok:
        return None, None, None, None, [], "", package_message

    reconstruction = _run_nav3r_full(
        uploaded_video=uploaded_video,
        uploaded_files=uploaded_files,
        video_sample_fps=float(video_sample_fps),
        device_name=device_name,
        nav3r_weights=DEFAULT_NAV3R_WEIGHTS,
        in_chans=6,
        mode=mode,
        prior_source="mvsplat",
        image_width=518,
        image_height=392,
        conf_percentile=float(conf_percentile),
        min_conf=float(min_conf),
        max_export_points=int(max_export_points),
        show_cam=bool(show_cam),
        stage1_pair_mode=stage1_pair_mode,
        stage1_anchor_index=0,
        stage1_max_pairs=int(stage1_max_pairs),
        mvsplat_ckpt=DEFAULT_STAGE1_CKPT,
        mvsplat_encoder_cfg=DEFAULT_STAGE1_CFG,
        mvsplat_width=256,
        mvsplat_height=256,
        min_opacity=float(min_opacity),
        max_points=120000,
        outlier_quantile=0.99,
        max_frames=int(max_frames),
        hint_confidence_mode="mask_confidence",
        local_hint_fusion=True,
        local_hint_hidden_dim=64,
        nav_instruction=nav_instruction,
        nav_goal_view=int(nav_goal_view),
        prepare_navr1_package=True,
    )
    viewer, glb_file, ply_file, stage1_file, status = reconstruction
    navr1_files: List[str] = []
    nav_plan_text = ""
    if glb_file:
        run_dir = Path(glb_file).parent
        package_path = run_dir / "navr1_scene_input.npz"
        manifest_path = run_dir / "navr1_scene_manifest.json"
        plan_path = run_dir / "navr1_navigation_plan.json"
        correctnav_package_path = run_dir / "correctnav_scene_input.npz"
        correctnav_manifest_path = run_dir / "correctnav_scene_manifest.json"
        correctnav_plan_path = run_dir / "correctnav_reviewed_plan.json"
        correctnav_plan, correctnav_error = _run_correctnav_policy(
            scene_path=correctnav_package_path,
            output_path=correctnav_plan_path,
            instruction=nav_instruction,
        )
        navr1_files = [
            str(path.resolve())
            for path in (
                package_path,
                manifest_path,
                plan_path,
                correctnav_package_path,
                correctnav_manifest_path,
                correctnav_plan_path,
            )
            if path.exists()
        ]
        if correctnav_plan is not None:
            review = correctnav_plan.get("first_action_review", {})
            geometry = review.get("geometry", {})
            parsed_actions = correctnav_plan.get("parsed_actions", [])
            nav_plan_text = (
                f"CorrectNav 原始输出：{correctnav_plan.get('model_text', '')}\n"
                f"解析动作：{' → '.join(parsed_actions)}\n"
                f"本轮批准执行：{correctnav_plan.get('approved_action', 'STOP')}\n"
                f"几何审核：{review.get('decision', '')}；"
                f"前方近距离={geometry.get('near_depth_m')} m\n\n"
                "闭环规则：每轮只执行第一个审核后的动作，然后重新采集图像、"
                "重建并规划；后续动作仅作建议，不会盲目连续执行。"
            )
            status += (
                " CorrectNav semantic policy executed; "
                f"approved_action={correctnav_plan.get('approved_action', 'STOP')}."
            )
            summary_path = run_dir / "summary_nav3r.json"
            if summary_path.exists():
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                bridge_summary = summary.setdefault("correctnav_bridge", {})
                bridge_summary.update(
                    {
                        "semantic_policy_executed": True,
                        "reviewed_plan": str(correctnav_plan_path.resolve()),
                        "approved_action": correctnav_plan.get(
                            "approved_action", "STOP"
                        ),
                        "model_path": DEFAULT_CORRECTNAV_MODEL,
                    }
                )
                summary_path.write_text(
                    json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
        elif plan_path.exists():
            plan = json.loads(plan_path.read_text(encoding="utf-8"))
            actions = [item["action"] for item in plan.get("actions", [])]
            preview = " → ".join(actions[:24])
            if len(actions) > 24:
                preview += f" → …（共 {len(actions)} 步）"
            nav_plan_text = (
                f"指令：{plan.get('instruction') or '未填写'}\n"
                f"观察帧路径：{plan.get('view_path', [])}\n"
                f"离线动作预览：{preview}\n\n"
                "注意：这是沿 zplusm 已观测相机轨迹生成的几何动作契约，"
                "不是尚未核验的 Nav-R1 权重输出。"
            )
        if correctnav_error:
            status += f" {correctnav_error}"
    return (
        viewer,
        glb_file,
        ply_file,
        stage1_file,
        navr1_files,
        nav_plan_text,
        status,
    )


def build_demo() -> gr.Blocks:
    package_ok, package_message = _validate_zplusm_package()
    default_device = "cuda:0" if torch.cuda.is_available() else "cpu"
    device_choices = [f"cuda:{index}" for index in range(8)] + ["cpu"]

    css = """
    .gradio-container { max-width: 1580px !important; }
    .hero { text-align: center; margin-bottom: 0.4rem; }
    .hero h1 { font-size: 2.15rem !important; margin-bottom: 0.35rem !important; }
    .subtle p { color: var(--body-text-color-subdued); line-height: 1.55; }
    .status textarea { font-family: Consolas, "Microsoft YaHei", monospace; }
    .pipeline { border-left: 4px solid #3b82f6; padding-left: 0.9rem; }
    """

    theme = gr.themes.Ocean()
    with gr.Blocks(
        title="Nav3R zplusm 重建 Demo",
        theme=theme,
        css=css,
    ) as demo:
        gr.Markdown(
            "# Nav3R zplusm：流式三维场景重建\n"
            "上传一段缓慢移动拍摄的视频，或同一场景的多张图片，生成可旋转查看的三维点云。",
            elem_classes=["hero"],
        )
        gr.Markdown(
            "**处理流程：** 输入图像 → 首次估计相机 → MVSplat 生成稀疏几何提示 → "
            "zplusm 按“深度 + 掩码 + 连续置信度”融合提示 → 输出稠密重建。",
            elem_classes=["pipeline"],
        )
        gr.Markdown(
            "建议画面移动平稳、相邻帧有较多重叠、光照稳定；默认最多均匀选取 8 帧。"
            "首次运行需要加载约 4.7 GB 权重，等待时间会明显长于后续运行。",
            elem_classes=["subtle"],
        )

        with gr.Row(equal_height=False):
            with gr.Column(scale=5):
                gr.Markdown("### 1. 输入")
                input_video = gr.Video(label="视频（可选）")
                input_images = gr.Files(
                    label="多张图片（可选，至少 2 张）",
                    file_count="multiple",
                    file_types=["image"],
                )
                nav_instruction = gr.Textbox(
                    label="导航/理解指令",
                    value="从当前观察位置出发，理解场景并前往最后一个观察位置。",
                    lines=2,
                )
                with gr.Row():
                    example_button = gr.Button("载入仓库示例")
                    preview_button = gr.Button("预览选帧")
                input_gallery = gr.Gallery(
                    label="实际使用的帧",
                    columns=4,
                    height=280,
                    object_fit="contain",
                    show_download_button=False,
                )
                run_button = gr.Button(
                    "开始 zplusm 三维重建",
                    variant="primary",
                    interactive=package_ok,
                )
                status = gr.Textbox(
                    label="运行状态",
                    value=package_message,
                    lines=5,
                    elem_classes=["status"],
                    interactive=False,
                )

            with gr.Column(scale=7):
                gr.Markdown("### 2. 重建结果")
                reconstruction_viewer = gr.Model3D(
                    label="三维点云（鼠标拖动旋转，滚轮缩放）",
                    height=690,
                    clear_color=[0.06, 0.07, 0.09, 1.0],
                )
                with gr.Row():
                    reconstruction_glb = gr.File(label="下载 GLB（带颜色和相机）")
                    reconstruction_ply = gr.File(label="下载 PLY 点云")
                stage1_ply = gr.File(label="下载 MVSplat 稀疏先验 PLY（诊断用）")
                navr1_bundle = gr.Files(
                    label="Nav-R1 联合输入包（NPZ / manifest / 离线动作计划）"
                )
                navr1_plan = gr.Textbox(
                    label="导航接口结果",
                    lines=6,
                    interactive=False,
                )

        with gr.Accordion("高级设置（新手保持默认即可）", open=False):
            with gr.Row():
                sample_fps = gr.Slider(
                    minimum=0.2,
                    maximum=5.0,
                    value=1.0,
                    step=0.1,
                    label="视频采样帧率",
                )
                max_frames = gr.Slider(
                    minimum=2,
                    maximum=16,
                    value=8,
                    step=1,
                    label="最多使用帧数",
                )
                device = gr.Dropdown(
                    choices=device_choices,
                    value=default_device,
                    label="运行设备",
                )
                mode = gr.Dropdown(
                    choices=["causal", "window", "full"],
                    value="causal",
                    label="推理模式",
                )
            with gr.Row():
                conf_percentile = gr.Slider(
                    minimum=0,
                    maximum=95,
                    value=50,
                    step=5,
                    label="输出置信度过滤百分位",
                )
                min_conf = gr.Number(value=1e-5, label="最低输出置信度")
                max_export_points = gr.Number(
                    value=2_000_000,
                    precision=0,
                    label="最多导出点数",
                )
                show_cam = gr.Checkbox(value=True, label="显示相机位置")
            with gr.Row():
                stage1_pair_mode = gr.Dropdown(
                    choices=["anchor_first", "adjacent", "all"],
                    value="anchor_first",
                    label="MVSplat 配对方式",
                )
                stage1_max_pairs = gr.Slider(
                    minimum=1,
                    maximum=16,
                    value=4,
                    step=1,
                    label="MVSplat 最多图像对",
                )
                min_opacity = gr.Slider(
                    minimum=0.0,
                    maximum=1.0,
                    value=0.2,
                    step=0.05,
                    label="MVSplat 最低 opacity",
                )
                nav_goal_view = gr.Slider(
                    minimum=-1,
                    maximum=7,
                    value=-1,
                    step=1,
                    label="离线验证目标帧（-1 表示最后一帧）",
                )
            gr.Markdown(
                f"固定模型：`{DEFAULT_NAV3R_WEIGHTS}`  \n"
                f"固定配置：`{DEFAULT_NAV3R_MODEL_CONFIG}`  \n"
                "本 Demo 强制使用 6 通道和连续置信度，防止误用旧版 5 通道配置。"
            )

        gr.Markdown(
            "说明：这个交互 Demo 面向任意图片，因此相机位姿由模型首次推理估计。"
            "正式 Raw Acc / Raw Completeness 测试使用数据集提供的 `input_both` 相机；"
            "两者口径不同，Demo 的肉眼效果不能直接当作正式指标。",
            elem_classes=["subtle"],
        )

        example_button.click(
            fn=_load_example,
            inputs=[],
            outputs=[input_images, input_gallery, status],
        )
        preview_button.click(
            fn=_preview_with_limit,
            inputs=[input_video, input_images, sample_fps, max_frames],
            outputs=[input_gallery, status],
        )
        run_event = run_button.click(
            fn=lambda: "正在加载模型并重建，请稍候……",
            inputs=[],
            outputs=[status],
            queue=False,
        )
        run_event.then(
            fn=_run_zplusm_demo,
            inputs=[
                input_video,
                input_images,
                sample_fps,
                max_frames,
                device,
                mode,
                conf_percentile,
                min_conf,
                max_export_points,
                show_cam,
                stage1_pair_mode,
                stage1_max_pairs,
                min_opacity,
                nav_instruction,
                nav_goal_view,
            ],
            outputs=[
                reconstruction_viewer,
                reconstruction_glb,
                reconstruction_ply,
                stage1_ply,
                navr1_bundle,
                navr1_plan,
                status,
            ],
            concurrency_limit=1,
        )
        gr.ClearButton(
            [
                input_video,
                input_images,
                input_gallery,
                reconstruction_viewer,
                reconstruction_glb,
                reconstruction_ply,
                stage1_ply,
                navr1_bundle,
                navr1_plan,
                status,
            ],
            value="清空输入与结果",
        )

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Nav3R zplusm reconstruction demo")
    parser.add_argument(
        "--server-name",
        default=os.getenv("NAV3R_SERVER_NAME", "127.0.0.1"),
        help="Use 0.0.0.0 only when remote access is protected by a firewall or tunnel.",
    )
    parser.add_argument(
        "--server-port",
        type=int,
        default=int(os.getenv("NAV3R_SERVER_PORT", "7860")),
    )
    parser.add_argument("--share", action="store_true", default=False)
    args = parser.parse_args()

    demo = build_demo()
    demo.queue(max_size=8, default_concurrency_limit=1).launch(
        server_name=args.server_name,
        server_port=args.server_port,
        share=args.share,
        show_error=True,
    )


if __name__ == "__main__":
    main()
