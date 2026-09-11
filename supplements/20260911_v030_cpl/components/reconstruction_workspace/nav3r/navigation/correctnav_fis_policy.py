from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

import cv2
import numpy as np

from nav3r.navigation.correctnav_policy import (
    CorrectNavPolicy,
    _prompt,
    align_frozen_vision_tower_to_rgb_projector,
)
from nav3r_fis.depth_features import (
    load_vln_resnet_depth_encoder,
    metric_depth_to_encoder_batch,
)
from nav3r_fis.point_validity import is_expected_trusted_voxel_shortage
from nav3r_fis.model import (
    CorrectNavFISAdapter,
    FastActionHead,
    FastInSlowScheduler,
    prepend_memory_prefix,
)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _pose_vector(pose_c2w: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    pose = np.asarray(pose_c2w, dtype=np.float64)
    if pose.shape != (4, 4):
        raise ValueError(f"pose_c2w must be [4,4], got {pose.shape}")
    quaternion = Rotation.from_matrix(pose[:3, :3]).as_quat()
    return np.asarray([*pose[:3, 3], *quaternion], dtype=np.float32)


class OnlineDepthTokenEncoder:
    """Frozen DD-PPO spatial encoder matching the training cache producer."""

    def __init__(
        self,
        *,
        vlnce_root: Path,
        checkpoint: Path,
        expected_checkpoint_sha256: str,
        device: str = "cuda:0",
        depth_max_m: float = 5.0,
        sensor_size: int = 384,
        encoder_input_size: int = 256,
    ) -> None:
        import torch
        from gym import spaces

        if _file_sha256(checkpoint) != expected_checkpoint_sha256:
            raise RuntimeError("DD-PPO depth checkpoint SHA256 mismatch")
        VlnResnetDepthEncoder = load_vln_resnet_depth_encoder(vlnce_root)

        self.torch = torch
        self.device = torch.device(device)
        self.depth_max_m = float(depth_max_m)
        self.sensor_size = int(sensor_size)
        self.encoder_input_size = int(encoder_input_size)
        observation_space = spaces.Dict(
            {
                "depth": spaces.Box(
                    low=0.0,
                    high=1.0,
                    shape=(self.encoder_input_size, self.encoder_input_size, 1),
                    dtype=np.float32,
                )
            }
        )
        wrapper = VlnResnetDepthEncoder(
            observation_space=observation_space,
            checkpoint=str(Path(checkpoint).resolve()),
            backbone="resnet50",
            trainable=False,
            spatial_output=True,
        ).to(self.device).eval()
        self.encoder = wrapper.visual_encoder
        self.output_dim = int(self.encoder.output_shape[0])
        self.token_count = int(
            self.encoder.output_shape[1] * self.encoder.output_shape[2]
        )
        for parameter in self.encoder.parameters():
            parameter.requires_grad_(False)

    def encode(self, depth_m: np.ndarray) -> tuple[Any, Any]:
        torch = self.torch
        import torch.nn.functional as F

        depth = np.asarray(depth_m, dtype=np.float32).squeeze()
        if depth.shape != (self.sensor_size, self.sensor_size):
            raise ValueError(
                f"depth observation must be {self.sensor_size}x{self.sensor_size}, "
                f"got {depth.shape}"
            )
        batch, valid = metric_depth_to_encoder_batch(
            depth,
            depth_max_m=self.depth_max_m,
            encoder_input_size=self.encoder_input_size,
            torch=torch,
            device=self.device,
        )
        with torch.inference_mode():
            encoded = self.encoder({"depth": batch})
            _, channels, height, width = encoded.shape
            tokens = encoded.permute(0, 2, 3, 1).reshape(1, height * width, channels)
            mask = F.adaptive_max_pool2d(valid.float(), (height, width)).bool()
        return tokens, mask.flatten(1)


class OnlinePointTokenEncoder:
    """Causal zplusm -> Sim(3) -> canonical Sonata/PTv3 point tokens."""

    def __init__(
        self,
        *,
        zplusm_weights: Path,
        expected_zplusm_sha256: str,
        sonata_checkpoint: Path,
        expected_sonata_sha256: str,
        device: str = "cuda:0",
        max_window_frames: int = 8,
        point_count: int = 131072,
        image_width: int = 518,
        image_height: int = 392,
    ) -> None:
        import torch
        from nav3r.integration.ptv3_bridge import PTV3PreprocessConfig
        from nav3r.integration.ptv3_token_encoder import PTV3TokenEncoder
        from nav3r.visualization.utils import get_stream3r_model

        if _file_sha256(zplusm_weights) != expected_zplusm_sha256:
            raise RuntimeError("zplusm checkpoint SHA256 mismatch")
        if _file_sha256(sonata_checkpoint) != expected_sonata_sha256:
            raise RuntimeError("Sonata checkpoint SHA256 mismatch")
        self.torch = torch
        self.device = torch.device(device)
        self.max_window_frames = int(max_window_frames)
        self.point_count = int(point_count)
        self.image_width = int(image_width)
        self.image_height = int(image_height)
        self.zplusm, self.load_report, self.load_prefix = get_stream3r_model(
            weights_path=str(Path(zplusm_weights).resolve()),
            in_chans=6,
            device=self.device,
            strict=False,
            local_hint_fusion=True,
            local_hint_hidden_dim=64,
            pose_uncertainty_fusion=False,
            pose_uncertainty_mass_preserving=False,
        )
        self.zplusm.eval()
        for parameter in self.zplusm.parameters():
            parameter.requires_grad_(False)
        self.point_encoder = PTV3TokenEncoder.from_sonata_pretrained(
            checkpoint=str(Path(sonata_checkpoint).resolve()),
            download_root=str(Path(sonata_checkpoint).resolve().parent),
            hidden_size=32,
            num_tokens=64,
            freeze_backbone=True,
            enable_flash=False,
            shuffle_orders=False,
        ).to(self.device).eval()
        self.preprocess = PTV3PreprocessConfig(
            grid_size_m=0.02,
            max_points=self.point_count,
            min_points=128,
            min_confidence=1e-5,
            confidence_percentile=25.0,
            max_range_m=12.0,
        )

    def _images_to_tensor(self, images_rgb: np.ndarray) -> Any:
        tensors = []
        for frame in np.asarray(images_rgb, dtype=np.uint8):
            resized = cv2.resize(
                frame,
                (self.image_width, self.image_height),
                interpolation=cv2.INTER_LINEAR,
            )
            tensors.append(
                self.torch.from_numpy(np.ascontiguousarray(resized))
                .permute(2, 0, 1)
                .float()
                .div_(255.0)
            )
        return self.torch.stack(tensors).to(self.device)

    def encode(
        self,
        images_rgb: np.ndarray,
        poses_c2w: np.ndarray,
    ) -> Dict[str, Any] | None:
        from nav3r.integration.navr1_bridge import _select_and_normalize_points
        from nav3r.integration.ptv3_bridge import PTV3PreprocessConfig
        from nav3r.integration.ptv3_token_encoder import numpy_ptv3_to_torch
        from nav3r.integration.sim3_alignment import apply_sim3, estimate_sim3
        from nav3r.integration.sonata_bridge import (
            prepare_sonata_from_sim3_aligned_navr1_package,
            select_fixed_reference_camera,
        )
        from nav3r.stream_session import StreamSession
        from nav3r.visualization.utils import predictions_to_export_dict

        started = time.perf_counter()
        images = np.asarray(images_rgb, dtype=np.uint8)[-self.max_window_frames :]
        known_poses = np.asarray(poses_c2w, dtype=np.float32)[
            -self.max_window_frames :
        ]
        if len(images) < 3 or len(images) != len(known_poses):
            return None
        torch_images = self._images_to_tensor(images)
        predictions = None
        session = StreamSession(self.zplusm, mode="causal")
        with self.torch.inference_mode():
            for index in range(len(torch_images)):
                predictions = session.forward_stream(
                    torch_images[index : index + 1][None]
                )
            session.clear()
            if predictions is None:
                return None
            export = predictions_to_export_dict(
                predictions=predictions,
                image_hw=(self.image_height, self.image_width),
            )
            predicted_w2c = np.asarray(export["extrinsic"], dtype=np.float32)
            if predicted_w2c.shape[-2:] == (3, 4):
                homogeneous = np.broadcast_to(
                    np.eye(4, dtype=np.float32),
                    predicted_w2c.shape[:-2] + (4, 4),
                ).copy()
                homogeneous[..., :3, :4] = predicted_w2c
                predicted_w2c = homogeneous
            predicted_c2w = np.linalg.inv(predicted_w2c)
            try:
                sim3 = estimate_sim3(
                    predicted_c2w[:, :3, 3], known_poses[:, :3, 3]
                )
            except ValueError:
                # Pure rotations / insufficient translation do not determine
                # a stable causal Sim(3).  This is an expected, explicitly
                # unavailable point observation, not a worker failure.
                return None
            source_images = np.asarray(export["images"])
            source_colors = (
                np.transpose(source_images, (0, 2, 3, 1))
                if source_images.shape[1] == 3
                else source_images
            )
            (
                points_world,
                _,
                point_colors,
                point_confidence,
                _,
                _,
            ) = _select_and_normalize_points(
                points=export["world_points"],
                colors=source_colors,
                confidence=export["world_points_conf"],
                max_points=self.point_count,
            )
            aligned = apply_sim3(points_world, sim3["matrix"]).astype(np.float32)
            center = np.median(aligned, axis=0).astype(np.float32)
            radii = np.linalg.norm(aligned - center, axis=1)
            scale = max(float(np.percentile(radii, 95.0)), 1e-6)
            package = {
                "point_cloud_world": aligned,
                "point_cloud_normalized": ((aligned - center) / scale).astype(
                    np.float32
                ),
                "point_colors_uint8": point_colors,
                "point_confidence": point_confidence,
                "point_center": center,
                "point_scale": np.asarray([scale], dtype=np.float32),
                "poses_c2w": known_poses,
            }
            try:
                reference = select_fixed_reference_camera(
                    package,
                    sim3_reconstruction_to_habitat=np.eye(4, dtype=np.float32),
                    camera_poses_c2w_opengl=known_poses,
                    config=self.preprocess,
                    grid_size_candidates_m=(0.05, 0.035, 0.02),
                )
                prepared = prepare_sonata_from_sim3_aligned_navr1_package(
                    package,
                    sim3_reconstruction_to_habitat=np.eye(4, dtype=np.float32),
                    reference_camera_c2w_opengl=reference[
                        "selected_pose_c2w_opengl"
                    ],
                    config=PTV3PreprocessConfig(**reference["preprocess_config"]),
                )
            except ValueError as error:
                if is_expected_trusted_voxel_shortage(error):
                    return None
                raise
            point_input = numpy_ptv3_to_torch(prepared, device=str(self.device))
            frozen = self.point_encoder.encode_frozen_backbone(point_input)
            tokens = frozen["pooled_backbone_features"]
            mask = frozen["point_token_mask"]
        return {
            "tokens": tokens,
            "valid_mask": mask,
            "reference_pose": np.asarray(
                reference["selected_pose_c2w_opengl"], dtype=np.float32
            ),
            "runtime": {
                "seconds": float(time.perf_counter() - started),
                "frames": int(len(images)),
                "point_count": int(len(aligned)),
                "trusted_voxels": int(reference["trusted_voxels"]),
                "sim3_scale": float(sim3["scale"]),
                "sim3_rmse_m": float(sim3["rmse_m"]),
                "future_frame_leakage": False,
                "canonical_reference": True,
                "peak_cuda_memory_allocated_mib": (
                    float(self.torch.cuda.max_memory_allocated(self.device) / (1024**2))
                    if self.torch.cuda.is_available()
                    else None
                ),
            },
        }


class PointTokenSidecarClient:
    """Filesystem RPC client for the isolated Python-3.10 PTv3 worker."""

    def __init__(
        self,
        *,
        python: Path,
        request_root: Path,
        repo_root: Path,
        sonata_root: Path,
        zplusm_weights: Path,
        expected_zplusm_sha256: str,
        sonata_checkpoint: Path,
        expected_sonata_sha256: str,
        max_window_frames: int = 8,
        startup_timeout_seconds: float = 900.0,
        request_timeout_seconds: float = 900.0,
    ) -> None:
        self.request_root = Path(request_root).resolve()
        self.request_root.mkdir(parents=True, exist_ok=False)
        self.request_timeout_seconds = float(request_timeout_seconds)
        self.request_index = 0
        self.log_path = self.request_root / "worker.log"
        self.log_handle = self.log_path.open("a", encoding="utf-8")
        environment = os.environ.copy()
        existing_pythonpath = environment.get("PYTHONPATH", "")
        environment["PYTHONPATH"] = os.pathsep.join(
            value
            for value in (
                str(Path(repo_root).resolve()),
                str(Path(sonata_root).resolve()),
                existing_pythonpath,
            )
            if value
        )
        command = [
            str(Path(python).resolve()),
            str(Path(repo_root).resolve() / "scripts/correctnav_fis_point_worker.py"),
            "--request-root",
            str(self.request_root),
            "--parent-pid",
            str(os.getpid()),
            "--zplusm-weights",
            str(Path(zplusm_weights).resolve()),
            "--zplusm-weights-sha256",
            expected_zplusm_sha256,
            "--sonata-checkpoint",
            str(Path(sonata_checkpoint).resolve()),
            "--sonata-checkpoint-sha256",
            expected_sonata_sha256,
            "--device",
            "cuda:0",
            "--max-window-frames",
            str(int(max_window_frames)),
        ]
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=self.log_handle,
            stderr=subprocess.STDOUT,
            env=environment,
        )
        ready = self.request_root / "ready.json"
        deadline = time.monotonic() + float(startup_timeout_seconds)
        while not ready.is_file():
            return_code = self.process.poll()
            if return_code is not None:
                self.log_handle.flush()
                tail = self.log_path.read_text(encoding="utf-8", errors="replace")[-8000:]
                raise RuntimeError(
                    f"PTv3 point sidecar exited during startup ({return_code}): {tail}"
                )
            if time.monotonic() >= deadline:
                raise TimeoutError("timed out waiting for the PTv3 point sidecar")
            time.sleep(0.5)
        ready_payload = json.loads(ready.read_text(encoding="utf-8"))
        if ready_payload.get("status") != "ready":
            raise RuntimeError(f"invalid PTv3 sidecar ready record: {ready_payload}")
        self.ready_payload = ready_payload

    @staticmethod
    def _atomic_json(path: Path, payload: Any) -> None:
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)

    @staticmethod
    def _atomic_npz(path: Path, **payload: Any) -> None:
        temporary = path.with_suffix(path.suffix + ".tmp")
        np.savez_compressed(temporary, **payload)
        produced = Path(str(temporary) + ".npz") if not temporary.exists() else temporary
        os.replace(produced, path)

    def encode(
        self, images_rgb: np.ndarray, poses_c2w: np.ndarray
    ) -> Dict[str, Any] | None:
        self.request_index += 1
        request_id = f"{self.request_index:06d}_{uuid.uuid4().hex}"
        input_path = self.request_root / f"input_{request_id}.npz"
        output_path = self.request_root / f"output_{request_id}.npz"
        request_path = self.request_root / f"request_{request_id}.json"
        response_path = self.request_root / f"response_{request_id}.json"
        self._atomic_npz(
            input_path,
            images_rgb=np.asarray(images_rgb, dtype=np.uint8),
            poses_c2w=np.asarray(poses_c2w, dtype=np.float32),
        )
        self._atomic_json(
            request_path,
            {
                "schema": "nav3r-correctnav-fis-point-request/v1",
                "request_id": request_id,
                "input_npz": str(input_path),
                "output_npz": str(output_path),
                "future_frame_leakage": False,
            },
        )
        deadline = time.monotonic() + self.request_timeout_seconds
        while not response_path.is_file():
            return_code = self.process.poll()
            if return_code is not None:
                raise RuntimeError(
                    f"PTv3 point sidecar exited during request ({return_code})"
                )
            if time.monotonic() >= deadline:
                raise TimeoutError(f"PTv3 point request timed out: {request_id}")
            time.sleep(0.2)
        response = json.loads(response_path.read_text(encoding="utf-8"))
        try:
            if response.get("status") == "unavailable":
                return None
            if response.get("status") != "complete":
                raise RuntimeError(f"PTv3 point request failed: {response}")
            with np.load(output_path, allow_pickle=False) as payload:
                tokens = self._torch.from_numpy(
                    np.asarray(payload["tokens"], dtype=np.float32)
                )
                valid_mask = self._torch.from_numpy(
                    np.asarray(payload["valid_mask"], dtype=bool)
                )
                reference_pose = np.asarray(
                    payload["reference_pose"], dtype=np.float32
                )
            return {
                "tokens": tokens,
                "valid_mask": valid_mask,
                "reference_pose": reference_pose,
                "runtime": response["runtime"],
            }
        finally:
            for path in (input_path, output_path, request_path, response_path):
                try:
                    path.unlink()
                except FileNotFoundError:
                    pass

    @property
    def _torch(self) -> Any:
        import torch

        return torch

    def close(self) -> None:
        if self.process.poll() is None:
            self._atomic_json(
                self.request_root / "shutdown.json",
                {"status": "requested", "parent_pid": os.getpid()},
            )
            try:
                self.process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                # Do not signal an unresponsive process.  The worker also exits
                # when its recorded parent PID disappears.
                pass
        self.log_handle.close()


class CorrectNavFISPolicy(CorrectNavPolicy):
    """LoRA-Qwen fast policy with cached multimodal slow memory."""

    ACTIONS = {
        "stop": "STOP",
        "move_forward": "MOVE_FORWARD",
        "turn_left": "TURN_LEFT",
        "turn_right": "TURN_RIGHT",
    }
    ABLATION_MODES = (
        "full",
        "depth_only",
        "point_only",
        "single_system",
        "zero_point",
    )

    def __init__(
        self,
        *,
        correctnav_root: Path,
        model_path: Path,
        vision_tower_path: Path,
        lora_path: Path,
        fis_adapter_path: Path,
        vlnce_root: Path,
        depth_checkpoint: Path,
        depth_checkpoint_sha256: str,
        zplusm_weights: Path,
        zplusm_weights_sha256: str,
        sonata_checkpoint: Path,
        sonata_checkpoint_sha256: str,
        device_map: str = "auto",
        slow_interval: int = 4,
        confidence_threshold: float = 0.45,
        max_point_age: int = 8,
        max_steps: int = 162,
        memory_tokens: int = 16,
        prediction_horizon: int = 4,
        depth_input_dim: int | None = None,
        point_input_dim: int | None = None,
        bottleneck_size: int = 256,
        max_point_frames: int = 8,
        sensor_size: int = 384,
        point_worker_python: Path | None = None,
        point_worker_root: Path | None = None,
        repo_root: Path | None = None,
        sonata_root: Path | None = None,
        ablation_mode: str = "full",
    ) -> None:
        if ablation_mode not in self.ABLATION_MODES:
            raise ValueError(f"unknown FIS ablation mode: {ablation_mode}")
        if ablation_mode in {"depth_only", "point_only", "single_system"} and int(
            slow_interval
        ) != 1:
            raise ValueError(f"{ablation_mode} requires slow_interval=1")
        super().__init__(
            correctnav_root=correctnav_root,
            model_path=model_path,
            vision_tower_path=vision_tower_path,
            device_map=device_map,
            max_new_tokens=1,
        )
        import torch
        from peft import PeftModel

        self.model = PeftModel.from_pretrained(
            self.model, str(Path(lora_path).resolve()), is_trainable=False
        ).eval()
        fis_vision_runtime_audit = align_frozen_vision_tower_to_rgb_projector(
            self.model.get_vision_tower(), self.model.get_model().mm_projector
        )
        if fis_vision_runtime_audit["vision_dtype"] != "torch.bfloat16":
            raise RuntimeError(
                "formal FIS inference requires a BF16 vision/projector path"
            )
        self.parameter_audit[
            "fis_vision_projector_runtime_alignment"
        ] = fis_vision_runtime_audit
        state = torch.load(
            fis_adapter_path, map_location="cpu", weights_only=False
        )
        inferred_depth_dim = int(
            state["depth_projector.token_mlp.0.weight"].shape[0]
        )
        inferred_point_dim = int(
            state["point_projector.token_mlp.0.weight"].shape[0]
        )
        if depth_input_dim is not None and int(depth_input_dim) != inferred_depth_dim:
            raise RuntimeError("configured depth input dim disagrees with FIS adapter")
        if point_input_dim is not None and int(point_input_dim) != inferred_point_dim:
            raise RuntimeError("configured point input dim disagrees with FIS adapter")
        depth_input_dim = inferred_depth_dim
        point_input_dim = inferred_point_dim
        self.fis_adapter = CorrectNavFISAdapter(
            hidden_size=int(self.model.config.hidden_size),
            depth_input_dim=int(depth_input_dim),
            point_input_dim=int(point_input_dim),
            bottleneck_size=int(bottleneck_size),
            num_memory_tokens=int(memory_tokens),
            prediction_horizon=int(prediction_horizon),
            num_attention_heads=8,
            time_dim=4,
            pose_dim=7,
        )
        self.fis_adapter.load_state_dict(state, strict=True)
        model_device = next(self.model.parameters()).device
        self.fis_adapter.to(model_device, dtype=torch.bfloat16).eval()
        self.depth_encoder = OnlineDepthTokenEncoder(
            vlnce_root=vlnce_root,
            checkpoint=depth_checkpoint,
            expected_checkpoint_sha256=depth_checkpoint_sha256,
            device=str(model_device),
            sensor_size=sensor_size,
        )
        if self.depth_encoder.output_dim != depth_input_dim:
            raise RuntimeError(
                "DD-PPO depth output dim disagrees with trained FIS adapter: "
                f"{self.depth_encoder.output_dim} != {depth_input_dim}"
            )
        if point_worker_python is not None:
            if point_worker_root is None or repo_root is None or sonata_root is None:
                raise ValueError(
                    "sidecar point encoding requires worker root, repo root, and Sonata root"
                )
            request_root = (
                Path(point_worker_root).resolve()
                / f"worker_{os.getpid()}_{uuid.uuid4().hex}"
            )
            self.point_encoder = PointTokenSidecarClient(
                python=point_worker_python,
                request_root=request_root,
                repo_root=repo_root,
                sonata_root=sonata_root,
                zplusm_weights=zplusm_weights,
                expected_zplusm_sha256=zplusm_weights_sha256,
                sonata_checkpoint=sonata_checkpoint,
                expected_sonata_sha256=sonata_checkpoint_sha256,
                max_window_frames=max_point_frames,
            )
        else:
            self.point_encoder = OnlinePointTokenEncoder(
                zplusm_weights=zplusm_weights,
                expected_zplusm_sha256=zplusm_weights_sha256,
                sonata_checkpoint=sonata_checkpoint,
                expected_sonata_sha256=sonata_checkpoint_sha256,
                device=str(model_device),
                max_window_frames=max_point_frames,
            )
        self.scheduler = FastInSlowScheduler(
            slow_interval=slow_interval,
            confidence_threshold=confidence_threshold,
            max_point_age=max_point_age,
        )
        self.max_steps = int(max_steps)
        self.prediction_horizon = int(prediction_horizon)
        self.cached_slow_memory = None
        self.cached_point: Dict[str, Any] | None = None
        self.point_refresh_step = -1
        self.last_confidence = 1.0
        self.ablation_mode = ablation_mode

    def reset_episode(self) -> None:
        self.scheduler.reset()
        self.cached_slow_memory = None
        self.cached_point = None
        self.point_refresh_step = -1
        self.last_confidence = 1.0

    def close(self) -> None:
        close = getattr(self.point_encoder, "close", None)
        if callable(close):
            close()

    def _prepare_rgb_language(
        self, images_rgb: np.ndarray, instruction: str
    ) -> tuple[Any, Any, Any]:
        torch = self.torch
        images = np.asarray(images_rgb, dtype=np.uint8)
        pixels = self.image_processor.preprocess(
            images, return_tensors="pt"
        )["pixel_values"]
        vision_tower = self.model.get_vision_tower()
        pixels = pixels.to(vision_tower.device, dtype=vision_tower.dtype)
        user = self.default_image_token + "\n" + _prompt(
            instruction=instruction,
            frame_count=len(images),
            prediction_horizon=self.prediction_horizon,
        )
        conversation = copy.deepcopy(self.conv_templates["qwen_1_5"])
        conversation.append_message(conversation.roles[0], user)
        conversation.append_message(conversation.roles[1], None)
        input_ids = self.tokenizer_image_token(
            conversation.get_prompt(),
            self.tokenizer,
            self.image_token_index,
            return_tensors="pt",
        ).unsqueeze(0)
        input_ids = input_ids.to(next(self.model.parameters()).device)
        attention = torch.ones_like(input_ids, dtype=torch.bool)
        prepared = self.model.prepare_inputs_labels_for_multimodal(
            input_ids,
            None,
            attention,
            None,
            None,
            [pixels],
            ["video"],
            image_sizes=None,
        )
        prepared_ids, _, prepared_mask, _, inputs_embeds, _ = prepared
        if inputs_embeds is None:
            token_ids = input_ids if prepared_ids is None else prepared_ids
            inputs_embeds = self.model.get_model().embed_tokens(token_ids)
        if prepared_mask is None:
            prepared_mask = attention
        return inputs_embeds, prepared_mask, pixels

    def predict(
        self,
        images_rgb: np.ndarray,
        instruction: str,
        prediction_horizon: int,
        *,
        depth_m: np.ndarray,
        current_pose_c2w: np.ndarray,
        history_poses_c2w: np.ndarray,
        step_index: int,
        previous_collision: bool = False,
        gate_conflict: bool = False,
        **_: Any,
    ) -> Mapping[str, Any]:
        if int(prediction_horizon) != self.prediction_horizon:
            raise ValueError("FIS prediction horizon differs from frozen checkpoint")
        torch = self.torch
        started = time.perf_counter()
        point_age = (
            0
            if self.cached_point is None
            else int(step_index) - self.point_refresh_step
        )
        decision = self.scheduler.decide(
            confidence=self.last_confidence,
            collision=previous_collision,
            gate_conflict=gate_conflict,
            point_age=point_age,
            force=self.cached_slow_memory is None,
        )
        if decision.step_index != int(step_index):
            raise RuntimeError(
                f"FIS scheduler step mismatch: {decision.step_index} != {step_index}"
            )

        inputs_embeds, prepared_mask, pixels = self._prepare_rgb_language(
            images_rgb, instruction
        )
        point_runtime: Dict[str, Any] | None = None
        if decision.refresh_slow:
            use_depth = self.ablation_mode not in {"point_only"}
            use_point = self.ablation_mode not in {"depth_only", "zero_point"}
            if use_depth:
                depth_tokens, depth_mask = self.depth_encoder.encode(depth_m)
            else:
                depth_tokens = torch.zeros(
                    1,
                    1,
                    self.fis_adapter.depth_projector.input_dim,
                    device=inputs_embeds.device,
                    dtype=torch.bfloat16,
                )
                depth_mask = torch.zeros(
                    1, 1, device=inputs_embeds.device, dtype=torch.bool
                )
            refreshed_point = (
                self.point_encoder.encode(images_rgb, history_poses_c2w)
                if use_point
                else None
            )
            if not use_point:
                self.cached_point = None
                self.point_refresh_step = -1
                point_runtime = {
                    "status": "ablated",
                    "ablation_mode": self.ablation_mode,
                    "future_frame_leakage": False,
                }
            if refreshed_point is None:
                if use_point:
                    point_runtime = {
                        "status": "unavailable",
                        "reason": "fewer_than_three_frames_degenerate_causal_sim3_or_insufficient_trusted_voxels",
                        "future_frame_leakage": False,
                    }
            if refreshed_point is not None:
                self.cached_point = refreshed_point
                self.point_refresh_step = int(step_index)
                point_runtime = dict(refreshed_point["runtime"])
                point_runtime["status"] = "complete"
            if self.cached_point is None:
                point_tokens = torch.zeros(
                    1,
                    1,
                    self.fis_adapter.point_projector.input_dim,
                    device=inputs_embeds.device,
                    dtype=torch.bfloat16,
                )
                point_mask = torch.zeros(
                    1, 1, device=inputs_embeds.device, dtype=torch.bool
                )
                point_pose = np.zeros(7, dtype=np.float32)
                point_refresh = 0
            else:
                point_tokens = self.cached_point["tokens"].to(
                    inputs_embeds.device, dtype=torch.bfloat16
                )
                point_mask = self.cached_point["valid_mask"].to(
                    inputs_embeds.device, dtype=torch.bool
                )
                point_pose = _pose_vector(self.cached_point["reference_pose"])
                point_refresh = self.point_refresh_step
            depth_tokens = depth_tokens.to(
                inputs_embeds.device, dtype=torch.bfloat16
            )
            depth_mask = depth_mask.to(inputs_embeds.device, dtype=torch.bool)
            depth_count = depth_tokens.shape[1]
            point_count = point_tokens.shape[1]
            depth_time_vector = torch.tensor(
                [
                    float(step_index / self.max_steps),
                    0.0,
                    float(np.sin(step_index)),
                    float(np.cos(step_index)),
                ],
                device=inputs_embeds.device,
                dtype=torch.bfloat16,
            )
            point_time_vector = torch.tensor(
                [
                    float(point_refresh / self.max_steps),
                    float((step_index - point_refresh) / 8.0),
                    float(np.sin(point_refresh)),
                    float(np.cos(point_refresh)),
                ],
                device=inputs_embeds.device,
                dtype=torch.bfloat16,
            )
            depth_pose_vector = torch.from_numpy(
                _pose_vector(current_pose_c2w)
            ).to(inputs_embeds.device, dtype=torch.bfloat16)
            point_pose_vector = torch.from_numpy(point_pose).to(
                inputs_embeds.device, dtype=torch.bfloat16
            )
            projected = self.fis_adapter.project_sensor_tokens(
                depth_tokens=depth_tokens,
                depth_valid_mask=depth_mask,
                point_tokens=point_tokens,
                point_valid_mask=point_mask,
                depth_time=depth_time_vector.view(1, 1, 4).expand(
                    1, depth_count, 4
                ),
                depth_pose=depth_pose_vector.view(1, 1, 7).expand(
                    1, depth_count, 7
                ),
                point_time=point_time_vector.view(1, 1, 4).expand(
                    1, point_count, 4
                ),
                point_pose=point_pose_vector.view(1, 1, 7).expand(
                    1, point_count, 7
                ),
            )
            previous = (
                None
                if self.cached_slow_memory is None
                or self.ablation_mode
                in {"depth_only", "point_only", "single_system"}
                else self.cached_slow_memory[:, 1:-1]
            )
            aligned_language_rgb = (
                self.fis_adapter.project_language_rgb_alignment(inputs_embeds)
            )
            self.cached_slow_memory = self.fis_adapter.refresh_slow_memory(
                language_rgb_tokens=aligned_language_rgb,
                language_rgb_valid_mask=prepared_mask.bool(),
                projected_sensor_streams=projected,
                previous_memory=previous,
            )

        if self.cached_slow_memory is None:
            raise RuntimeError("FIS slow memory was not initialized")
        joined_embeds, joined_mask, _ = prepend_memory_prefix(
            inputs_embeds,
            prepared_mask,
            None,
            self.cached_slow_memory,
        )
        with torch.inference_mode():
            output = self.model(
                input_ids=None,
                attention_mask=joined_mask,
                position_ids=None,
                inputs_embeds=joined_embeds,
                use_cache=False,
                return_dict=True,
                output_hidden_states=True,
            )
            current_hidden = output.hidden_states[-1][
                :, self.cached_slow_memory.shape[1] :
            ]
            logits = self.fis_adapter.fast_logits(
                current_tokens=current_hidden,
                current_valid_mask=prepared_mask.bool(),
                slow_memory=self.cached_slow_memory,
            )
            probabilities = logits.float().softmax(dim=-1)
            auxiliary_logits = self.fis_adapter.goal_auxiliary_logits(
                self.cached_slow_memory
            )
            auxiliary_probabilities = {
                name: value.float().softmax(dim=-1)
                for name, value in auxiliary_logits.items()
            }
            action_ids = logits.argmax(dim=-1)[0].tolist()
        action_names = FastActionHead.decode(action_ids)
        actions = [self.ACTIONS[name] for name in action_names]
        confidence = float(probabilities[0, 0].max().item())
        stop_probability = float(probabilities[0, 0, 0].item())
        visibility_probability = float(
            auxiliary_probabilities["visibility"][0, 1].item()
        )
        direction_bin = int(
            auxiliary_probabilities["direction"][0].argmax().item()
        )
        distance_bin = int(
            auxiliary_probabilities["distance"][0].argmax().item()
        )
        distance_ranges = ("<1m", "1-3m", "3-5m", "5-10m", ">=10m")
        slow_subgoal = {
            "source": "trained_slow_memory_goal_auxiliary_heads",
            "visibility_probability": visibility_probability,
            "visible": bool(visibility_probability >= 0.5),
            "direction_bin": direction_bin,
            "direction_bins": 8,
            "distance_bin": distance_bin,
            "distance_range": distance_ranges[distance_bin],
            "text": (
                f"visible={int(visibility_probability >= 0.5)} "
                f"dir_bin={direction_bin}/8 dist={distance_ranges[distance_bin]}"
            ),
        }
        self.last_confidence = confidence
        return {
            "text": "Final Answer: " + ", ".join(actions),
            "actions": actions,
            "action_logits": logits[0].float().cpu().tolist(),
            "confidence": confidence,
            "stop_probability": stop_probability,
            "slow_refresh": bool(decision.refresh_slow),
            "slow_refresh_reasons": list(decision.reasons),
            "slow_subgoal": slow_subgoal,
            "point_available": self.cached_point is not None,
            "point_age": (
                None
                if self.cached_point is None
                else int(step_index) - self.point_refresh_step
            ),
            "point_runtime": point_runtime,
            "fis_ablation": self.ablation_mode,
            "modality_used": {
                "language": True,
                "rgb": True,
                "depth": self.ablation_mode != "point_only",
                "point": (
                    self.ablation_mode not in {"depth_only", "zero_point"}
                    and self.cached_point is not None
                ),
            },
            "runtime": {
                "inference_seconds": float(time.perf_counter() - started),
                "frames": int(len(images_rgb)),
                "pixel_values_shape": list(pixels.shape),
                "policy": "correctnav_lora_qwen_hidden_to_fis_fast_head",
                "model_load_seconds": float(self.load_seconds),
                "device_map": self.device_map,
                "attention_implementation": "sdpa",
                "torch_dtype": "bfloat16",
                "prompt_profile": self.prompt_profile,
                "pixel_values_dtype": str(pixels.dtype),
                "generation_cuda_autocast": False,
                "action_decoder": "fis_fast_action_head",
                "action_parser_profile": "fis_fast_action_head_argmax",
                "effective_max_new_tokens": None,
                "vision_tower_path": self.vision_tower_path,
                "parameter_audit": self.parameter_audit,
                "peak_cuda_memory_allocated_mib": (
                    float(torch.cuda.max_memory_allocated() / (1024**2))
                    if torch.cuda.is_available()
                    else None
                ),
            },
        }
