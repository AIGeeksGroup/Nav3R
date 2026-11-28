#!/usr/bin/env python3
"""Generate the E7 "bare route" understanding package (bare_frame program, 2026-09-18).

Writes a NEW directory R/publication/bare_e7_understanding36_<date>_<rev>/ holding

  selection36.json     the frozen 36-scene manifest of the long-history v2 pipeline (one matched
                       val episode per scene; canonical selection SHA ed737ace...), copied verbatim
                       and verified against v2/preregistration.json
  package_config.json  every path / SHA / rule the package scripts read (GPU whitelist 4,5,6,7,
                       2 jobs per GPU, 30 GiB free, chunk size, slots, smoke rule, weights)
  run_routes.py        E1-style resource-only scheduler: BARE self-driven route (policy mtu3d_baseline,
                       no task adapter, no point adapter, no v183), 500 actions, 12-turn scan, natural
                       STOP, per-decision same-state capture (E2 v26 payload) via the unchanged worker
                       capture path; per job the semantic GT step; STOP_REQUEST; smoke mode
  driver_entry.py      runner wrapper (val capture admitted for the bare policy, no geodesic teacher,
                       v2 long-history row per decision, 64-action smoke budget)
  worker_entry.py      worker wrapper (assertions: task_adapter None, point system shadow only,
                       executed Ground/og3d/Decision bitwise equal to the raw bare logits; same-state
                       row; v2 observation/support export; per-decision audit row)
  e7_support.py        protocol utilities + SHA-pinned reuse of the v2 modules
  semantic_gt.py       official semantic-instance GT step (pinned v2 labeler), run after the routes
  preflight.py         CPU unit tests + preregistration freeze (writes preregistration.json before any route)
  pinned/scripts/      byte SNAPSHOT of the staging files the package executes or imports for the replay
                       (worker, driver, launcher, evaluate_e7_replay.py, evaluate_v182b_offline_gate.py,
                       train_online_candidate_local_ptv3_mtu3d_v26.py) + pinned/PINNED.json; the wrappers
                       exec the snapshot and the launcher text is piped from it, so later edits of the shared
                       staging directory cannot invalidate a preregistered package (nav3r/integration modules
                       are still imported live and SHA-checked at every launch: drift refuses, never runs silently)
  README_ZH.md

``--dry-run`` prints the tree and the config (and, with ``--run-tests``, generates the package into a
temporary directory and runs its preflight unit tests there) without creating anything under
R/publication.  Nothing is ever launched by this script.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

S = Path(__file__).resolve().parents[1]
R_DEFAULT = S.parents[2]  # .../runtime
TEMPLATES = S / "scripts" / "bare_e7_package"
TEMPLATE_FILES = ("run_routes.py", "driver_entry.py", "worker_entry.py", "e7_support.py", "semantic_gt.py", "preflight.py")
SNAPSHOT_FILES = (  # copied byte-for-byte into <package>/pinned/scripts/
    "scripts/mtu3d_objectnav_worker.py",
    "scripts/run_mtu3d_objectnav_ab.py",
    "scripts/run_objectnav_v26_eval_h100.sh",
    "scripts/evaluate_e7_replay.py",
    "scripts/evaluate_v182b_offline_gate.py",
    "scripts/train_online_candidate_local_ptv3_mtu3d_v26.py",
)
E1_PACKAGE = "publication/bare_e1_full983_20260918_r1"
CODE_FILES = (
    "scripts/mtu3d_objectnav_worker.py",
    "scripts/run_mtu3d_objectnav_ab.py",
    "scripts/run_objectnav_v26_eval_h100.sh",
    "scripts/evaluate_e7_replay.py",
    "scripts/evaluate_v182b_offline_gate.py",
    "scripts/train_online_candidate_local_ptv3_mtu3d_v26.py",
    "scripts/make_bare_e7_package.py",
    "nav3r/integration/mtu3d_ptv3_candidate_memory.py",
    "nav3r/integration/mtu3d_ptv3_layer34_quality_gate_v182.py",
    "nav3r/integration/mtu3d_ptv3_active_class_safe_v183.py",
    "nav3r/integration/objectnav_shared_counterfactual_v152.py",
    "nav3r/integration/sonata_bridge.py",
)
V2_NAME = "publication/physbench_understanding_long_history_v2_20260915_r1"
V2_MODULES = (
    "source/long_history_support.py",
    "source/evaluate_long_history.py",
    "source/prepare_and_probe_semantics.py",
    "overlay/paired_support.py",
    "overlay/semantic_support_export.py",
    "overlay/selection36.json",
    "preregistration.json",
)
SELECTION_CANONICAL_SHA256 = "ed737ace109ee3c78be97526eb1b259caed11342849fd3cbcb13c05458a00856"
WEIGHTS = (
    "mtu3d/checkpoints/stage1-pretrain-all/pytorch_model.bin",
    "mtu3d/checkpoints/stage2-fine-tune-ovon/pytorch_model.bin",
    "ptv3/checkpoints/sonata.pth",
    "zplusm/checkpoints/model.safetensors",
    "mvsplat/checkpoints/re10k.ckpt",
    "mvsplat/configs/costvolume_re10k.yaml",
    "fastsam/checkpoints/FastSAM-x.pt",
)
UNUSED_ADAPTER = "ptv3/objectnav_v182_layer34_gate_formal_r2_seed123_20260823/best_adapter_v182.pt"
SLOTS = [[12, 50], [50, 100], [100, 150], [150, 200], [200, 250], [250, 300], [300, 350], [350, 400], [400, 450], [450, 500]]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_selection_sha256(payload: dict) -> str:
    body = {k: v for k, v in payload.items() if k != "selection_sha256"}
    return hashlib.sha256(json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def verify_manifest(v2: Path) -> tuple[Path, dict]:
    selection_path = v2 / "overlay/selection36.json"
    payload = json.loads(selection_path.read_text(encoding="utf-8"))
    prereg = json.loads((v2 / "preregistration.json").read_text(encoding="utf-8"))
    if payload["selection_sha256"] != SELECTION_CANONICAL_SHA256:
        raise SystemExit(f"v2 selection sha mismatch: {payload['selection_sha256']}")
    if canonical_selection_sha256(payload) != SELECTION_CANONICAL_SHA256:
        raise SystemExit("v2 selection canonical hash does not reproduce")
    if prereg["selection_sha256"] != SELECTION_CANONICAL_SHA256:
        raise SystemExit("v2 preregistration.json selection_sha256 differs")
    eps = payload["episodes"]
    if not (len(eps) == 36 and len({e["scene_id"] for e in eps}) == 36 and len({e["identity_sha256"] for e in eps}) == 36):
        raise SystemExit("v2 selection is not 36 scenes x 1 episode")
    if payload.get("uses_outcomes") is not False:
        raise SystemExit("v2 selection must be outcome-free")
    return selection_path, payload


def verify_semantic_assets(v2: Path, payload: dict) -> dict:
    root = v2 / "assets/evaluation_scene_root"
    config = root / "hm3d_annotated_val_basis.scene_dataset_config.json"
    if not config.is_file():
        raise SystemExit(f"v2 semantic scene dataset config missing: {config}")
    missing = []
    for e in payload["episodes"]:
        scene = e["scene_id"]
        if len(list(root.glob(f"*-{scene}/{scene}.semantic.glb"))) != 1 or len(list(root.glob(f"*-{scene}/{scene}.basis.glb"))) != 1:
            missing.append(scene)
    if missing:
        raise SystemExit(f"v2 semantic assets missing for scenes: {missing}")
    return dict(root=str(root), config=str(config), config_sha256=sha256_file(config), scenes=36)


def build_config(args, runtime_root: Path) -> dict:
    v2 = runtime_root / V2_NAME
    if not v2.is_dir():
        raise SystemExit(f"v2 pipeline directory missing: {v2}")
    selection_path, payload = verify_manifest(v2)
    for rel in CODE_FILES:
        if not (S / rel).is_file():
            raise SystemExit(f"missing code file: {S / rel}")
    for rel in V2_MODULES:
        if not (v2 / rel).is_file():
            raise SystemExit(f"missing v2 module: {v2 / rel}")
    for rel in WEIGHTS + (UNUSED_ADAPTER,):
        if not (runtime_root / rel).is_file():
            raise SystemExit(f"missing weight: {runtime_root / rel}")
    assets = verify_semantic_assets(v2, payload)
    gpus = [int(g) for g in args.gpus.split(",") if g.strip()]
    if not gpus or not set(gpus) <= {4, 5, 6, 7}:
        raise SystemExit("GPU whitelist must be a subset of 4,5,6,7")
    return dict(
        schema="nav3r-bare-frame-E7-package-config/v1", program="bare_frame_program_20260918", experiment_id="E7",
        generated=time.time(), generated_by="scripts/make_bare_e7_package.py",
        runtime_root=str(runtime_root), code_root=str(S), v2_root=str(v2),
        code_sha256={rel: sha256_file(S / rel) for rel in CODE_FILES},
        v2_module_sha256={rel: sha256_file(v2 / rel) for rel in V2_MODULES},
        selection_file="selection36.json", selection_source=str(selection_path), selection_file_sha256=sha256_file(selection_path),
        selection_canonical_sha256=SELECTION_CANONICAL_SHA256, episode_count=36, scene_count=36,
        semantic_assets=assets,
        allowed_gpus=gpus, jobs_per_gpu=int(args.jobs_per_gpu), min_free_mib=int(args.min_free_mib), smoke_max_used_mib=60000,
        per_job_mib=int(args.per_job_mib), launch_spacing_s=float(args.launch_spacing_s), gpu_sample_interval_s=5.0,
        max_attempts_per_identity=int(args.max_attempts), external_scheduler_status=[E1_PACKAGE + "/scheduler_status.json"], e1_package=E1_PACKAGE,
        chunk_size=int(args.chunk_size), formal_actions=500, smoke_actions=64, initial_scan_actions=12,
        slots=SLOTS, stages=dict(early="[12,100)", middle="[100,200)", late="[200,500)"),
        policy="mtu3d_baseline", rollout_policy="frozen_mtu3d_baseline", task_adapter=None, point_adapter=None, v183=False,
        zplusm_navigation_update_schedule="defer_commit_until_translation",
        unused_adapter_cli_path=UNUSED_ADAPTER, unused_adapter_sha256=sha256_file(runtime_root / UNUSED_ADAPTER),
        weights={rel: sha256_file(runtime_root / rel) for rel in WEIGHTS},
        v132_anywhere=False,
    )


def readme(cfg: dict, name: str) -> str:
    return "\n".join([
        f"# {name}", "",
        "bare_frame 计划 E7：36 场景 × 裸 MTU3D 自驱路线（同状态缓存），语义实例 GT 在路线之后独立回放；点云读出（v182b raw / public / 部署 v183）稍后由 `scripts/evaluate_e7_replay.py` 在完全相同的状态与候选集合上回放，无需重新导航。", "",
        f"- 代码：`{cfg['code_root']}`（bare_frame_20260918 暂存副本；worker/driver 的 SHA 见 package_config.json）。`driver_entry.py` / `worker_entry.py` 仅在内存插入只读断言、同状态行与 v2 的观测/支撑点导出；磁盘上的源文件不改。",
        "- 策略：`--policy mtu3d_baseline`，无 `--task-adapter`，无点云 adapter，无 v183，500 步，12 步初始扫描，`defer_commit_until_translation`；点云运行时（ZPlusM + 冻结 PTv3）只作影子，用 worker 自带的 E2 采集路径保存 v26 决策缓存；每个决策断言执行的 Ground/og3d/Decision 与裸 stage-2 logits 逐位相等。",
        f"- 身份：`selection36.json` = v2 预注册 manifest（canonical SHA `{cfg['selection_canonical_sha256'][:12]}…`；36 场景各 1 回合；场景顺序 sha256(20260915:scene_id)）。",
        "- 采样：每个固定动作槽 [12,50),[50,100),…,[450,500) 取首个自然高层决策；缺槽不补；全部自然决策都缓存。early=[12,100) middle=[100,200) late=[200,500)。",
        "- 标签：官方语义实例（≥50 支撑点、过半属于目标实例、1 mm 几何一致；历史帧 ≥231 像素记为已见目标），由 `semantic_gt.py` 用 SHA 固定的 v2 标注器在路线之后计算，策略永远看不到。",
        f"- 调度：仅 GPU {cfg['allowed_gpus']}，每卡 ≤{cfg['jobs_per_gpu']} 任务；一张卡只有在（a）卡上没有尚未产出首条审计行的本包任务、（b）该卡最近 {cfg['launch_spacing_s']:.0f} s 内没有本包启动、（c）nvidia-smi 空闲显存减去外部调度器（{cfg['external_scheduler_status']}）中 {cfg['launch_spacing_s']:.0f} s 内新启动任务的预留（每任务 max({cfg['per_job_mib']} MiB, 冒烟实测峰值)）仍 ≥{cfg['min_free_mib']} MiB 时才接新任务；每个任务的显存由 `gpu_samples.jsonl` 每 {cfg['gpu_sample_interval_s']:.0f} s 采样，峰值写入 completion.json；{cfg['chunk_size']} 场景一片，manifest 顺序；每片导航完成后在同卡跑语义 GT；`STOP_REQUEST` 停止派发；只派发没有完整记录的身份（片内已完成身份不再导航），每身份最多 {cfg['max_attempts_per_identity']} 次尝试且只因技术故障重试；从不 kill/renice 他人进程。",
        "- 代码固定：`pinned/scripts/` 是生成包时对 staging worker/driver/launcher 及回放用 evaluator/v26 trainer 的逐字节快照，wrapper 执行的是快照；worker 实时导入的 `nav3r/integration/*` 在每次启动/回放前按 SHA 校验，漂移即拒绝（`plan`/`status` 打印 code_drift 报告）。",
        "- 预注册：`preflight.py` 在任何路线之前写 `preregistration.json`（并核对 runs/、smoke_runs/、controller_logs/ 为空、无调度锁、快照与实时代码均等于 pin）；主终点 = 同状态 OSG-Acc（已见目标状态，全时期）配对差 point_deployed − bare，非劣性：95% 场景 bootstrap CI 下界 ≥ −2 pp；增益主张需 CI 排除 0；NLL/MRR/AP 探索性，Bonferroni×3。",
        "- 读出检查点：正式回放前必须先写 `preregistration_amendment_readouts.json`（schema nav3r-bare-frame-E7-readout-amendment/v1，含 gate/source 的 sha256）；evaluator 没有该文件、文件晚于回放开始、或 sha256 不符时拒绝点云读出；`--pipeline-smoke-only` 仅用于流程检查，结果标记为无意义且无判定规则。",
        "- 影子侧技术故障：ZPlusM/PTv3 影子运行时抛错会确定性地终止该回合；该身份技术性重试一次，仍失败则记为缺失（原因写入 completion.json / status.exhausted），配对场景分析只用完整身份；E1 同身份路线一致性（steps/STOP/action_trace）作为信息性审计写入 completion.json 与 status。",
        "", "## 命令", "", "```",
        "PY=$R/physbench_envs/envs/physbench-objectnav-habitat39/bin/python",
        "$PY preflight.py --tests-only        # CPU 单测",
        "$PY preflight.py                     # 冻结 preregistration.json（一次）",
        "$PY run_routes.py plan               # 派发列表，不启动",
        "$PY run_routes.py smoke --gpu 4      # 单路线 64 动作冒烟 + 语义 GT（启动时该卡已用 < 60000 MiB；采样任务显存峰值）",
        "nohup $PY run_routes.py schedule > scheduler.log 2>&1 &   # 由负责人启动全量 36 路线",
        "$PY run_routes.py status              # 完成度 / 重复记录 / code_drift / E1 一致性",
        "# 读出回放（mtu3d env；运行本包的快照 evaluator，不运行 staging 里的实时文件）：",
        "PYTHONDONTWRITEBYTECODE=1 $R/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python pinned/scripts/evaluate_e7_replay.py --package <this dir> --out <new dir> \\",
        "   [--gate-checkpoint <v182b gate .pt> [--source-checkpoint ...] --project-root $S --stage2-checkpoint ... --sonata-checkpoint ... --device cuda]",
        "#   正式点云读出前先写 preregistration_amendment_readouts.json；流程检查用 --pipeline-smoke-only --allow-partial --out .../smoke_runs/...",
        "```", "",
        "冒烟结果在 `smoke_runs/`，不进入任何终点。", ""])


def plan(args, runtime_root: Path):
    cfg = build_config(args, runtime_root)
    name = f"bare_e7_understanding36_{args.date}_{args.revision}"
    dest = (args.output_root or (runtime_root / "publication")) / name
    files = {
        "package_config.json": (json.dumps(cfg, indent=2, ensure_ascii=False) + "\n").encode(),
        "README_ZH.md": readme(cfg, name).encode(),
        cfg["selection_file"]: Path(cfg["selection_source"]).read_bytes(),
    }
    for f in TEMPLATE_FILES:
        files[f] = (TEMPLATES / f).read_bytes()
    pinned = {}
    for rel in SNAPSHOT_FILES:
        data = (S / rel).read_bytes()
        files["pinned/scripts/" + Path(rel).name] = data
        pinned[Path(rel).name] = dict(source=str(S / rel), sha256=hashlib.sha256(data).hexdigest(), bytes=len(data),
                                     source_mtime=os.stat(S / rel).st_mtime)
        assert pinned[Path(rel).name]["sha256"] == cfg["code_sha256"][rel]
    files["pinned/PINNED.json"] = (json.dumps(dict(schema="nav3r-bare-frame-E7-pinned-snapshot/v1", taken=time.time(), code_root=str(S), files=pinned,
                                                   note="byte copies of the staging files this package executes (worker/driver/launcher) or imports for the "
                                                        "replay (evaluators, v26 trainer); the wrappers exec these, never the live staging files"),
                                              indent=2) + "\n").encode()
    return dest, files, cfg


def write_package(dest: Path, files: dict) -> None:
    if not (dest.name.startswith("bare_") and "20260918" in dest.name):
        raise SystemExit("package directory must be named bare_*20260918* (remote write rule)")
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "pinned" / "scripts").mkdir(parents=True)
    for name, data in files.items():
        (dest / name).write_bytes(data)
    for sub in ("runs", "smoke_runs", "controller_logs"):
        (dest / sub).mkdir()


def run_tests_in_temp(files: dict) -> int:
    with tempfile.TemporaryDirectory(prefix="bare_e7_dryrun_20260918_") as tmp:
        dest = Path(tmp) / "bare_e7_dryrun_pkg_20260918"
        write_package(dest, files)
        proc = subprocess.run([sys.executable, str(dest / "preflight.py"), "--tests-only"], cwd=str(dest), text=True, capture_output=True,
                              env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        sys.stdout.write(proc.stdout)
        sys.stderr.write(proc.stderr)
        return proc.returncode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--date", default="20260918")
    parser.add_argument("--revision", default="r1")
    parser.add_argument("--output-root", type=Path, help="default R/publication")
    parser.add_argument("--runtime-root", type=Path, default=R_DEFAULT)
    parser.add_argument("--gpus", default="4,5,6,7", help="GPU whitelist for the scheduler (subset of 4,5,6,7)")
    parser.add_argument("--jobs-per-gpu", type=int, default=2)
    parser.add_argument("--min-free-mib", type=int, default=30720, help="free memory required at launch (30 GiB)")
    parser.add_argument("--chunk-size", type=int, default=4, help="scenes per navigation job (v2 formal shards used 4)")
    parser.add_argument("--per-job-mib", type=int, default=16384,
                        help="memory reserved per E7 job while it warms up (default 16 GiB: E2-class capture processes show 10-11 GB in nvidia-smi plus the "
                             "habitat driver); the scheduler uses max(this, the peak measured by a validated smoke)")
    parser.add_argument("--launch-spacing-s", type=float, default=180.0,
                        help="a card takes no second E7 job within this interval after a launch on it, and foreign jobs younger than this reserve per-job memory")
    parser.add_argument("--max-attempts", type=int, default=2, help="navigation attempts per identity (technical failures only; never outcome-driven)")
    parser.add_argument("--dry-run", action="store_true", help="print the tree/config; create nothing under R/publication")
    parser.add_argument("--run-tests", action="store_true", help="with --dry-run: generate into a temp dir and run the preflight unit tests")
    args = parser.parse_args()
    dest, files, cfg = plan(args, args.runtime_root.resolve())
    if args.dry_run:
        tree = {name: len(data) for name, data in files.items()}
        print(json.dumps(dict(dry_run=True, would_create=str(dest), files=tree, directories=["runs", "smoke_runs", "controller_logs", "pinned/scripts"],
                              episodes=cfg["episode_count"], scenes=cfg["scene_count"], chunk_size=cfg["chunk_size"], jobs=-(-36 // cfg["chunk_size"]),
                              allowed_gpus=cfg["allowed_gpus"], jobs_per_gpu=cfg["jobs_per_gpu"], min_free_mib=cfg["min_free_mib"],
                              per_job_mib=cfg["per_job_mib"], launch_spacing_s=cfg["launch_spacing_s"], max_attempts_per_identity=cfg["max_attempts_per_identity"],
                              external_scheduler_status=cfg["external_scheduler_status"],
                              selection_canonical_sha256=cfg["selection_canonical_sha256"], code_sha256=cfg["code_sha256"],
                              v2_module_sha256=cfg["v2_module_sha256"], not_launched=True), indent=2))
        print("---- README_ZH.md ----")
        print(files["README_ZH.md"].decode())
        if args.run_tests:
            rc = run_tests_in_temp(files)
            print(json.dumps(dict(package_unit_tests_exit_code=rc)))
            return rc
        return 0
    if dest.exists():
        raise SystemExit(f"{dest} exists; bump --revision")
    write_package(dest, files)
    print(json.dumps(dict(created=str(dest), files=sorted(files),
                          next=["$PY preflight.py", "$PY run_routes.py smoke --gpu 4", "lead launches: nohup $PY run_routes.py schedule > scheduler.log 2>&1 &"]), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
