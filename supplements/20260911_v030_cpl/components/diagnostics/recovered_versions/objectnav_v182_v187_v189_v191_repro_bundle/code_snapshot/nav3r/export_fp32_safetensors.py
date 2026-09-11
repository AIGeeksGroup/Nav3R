#!/usr/bin/env python
from __future__ import annotations

import argparse
import inspect
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from safetensors.torch import save_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Export a single-file fp32 .safetensors checkpoint from either "
            "a DeepSpeed ZeRO checkpoint directory or an existing .ckpt/.pt file."
        )
    )
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        "--checkpoint_dir",
        type=str,
        default=None,
        help="DeepSpeed ZeRO checkpoint directory (for conversion to a single fp32 .ckpt).",
    )
    source_group.add_argument(
        "--checkpoint_file",
        type=str,
        default=None,
        help="Existing .ckpt/.pt file to convert directly.",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default=None,
        help="Optional DeepSpeed checkpoint tag. Leave empty for latest/default.",
    )
    parser.add_argument(
        "--output_ckpt",
        type=str,
        default="weights/nav3r/exported_fp32.ckpt",
        help="Output path for merged fp32 .ckpt (used when --checkpoint_dir is set).",
    )
    parser.add_argument(
        "--output_safetensors",
        type=str,
        default="weights/nav3r/exported_fp32.safetensors",
        help="Output path for fp32 safetensors.",
    )
    parser.add_argument(
        "--exclude_frozen_parameters",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "If supported by Lightning utility, exclude frozen params when merging "
            "DeepSpeed checkpoints."
        ),
    )
    parser.add_argument(
        "--verify_strict",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Run strict STream3R loading check on exported .safetensors.",
    )
    parser.add_argument(
        "--in_chans",
        type=int,
        default=5,
        help="Model input channels used for strict verification.",
    )
    parser.add_argument(
        "--local_hint_fusion",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable the phase-3 local confidence gate during strict verification.",
    )
    parser.add_argument("--local_hint_hidden_dim", type=int, default=64)
    return parser.parse_args()


def _is_tensor_dict(dct: Dict[str, Any]) -> bool:
    return len(dct) > 0 and all(isinstance(v, torch.Tensor) for v in dct.values())


def _find_state_dict(obj: Any) -> Optional[Dict[str, torch.Tensor]]:
    if isinstance(obj, dict):
        if _is_tensor_dict(obj):
            return obj  # type: ignore[return-value]

        for key in ("state_dict", "model", "module", "net", "model_state_dict"):
            child = obj.get(key)
            if isinstance(child, dict):
                found = _find_state_dict(child)
                if found is not None:
                    return found

        best: Optional[Dict[str, torch.Tensor]] = None
        for value in obj.values():
            found = _find_state_dict(value)
            if found is None:
                continue
            if best is None or len(found) > len(best):
                best = found
        return best

    if isinstance(obj, (list, tuple)):
        best = None
        for value in obj:
            found = _find_state_dict(value)
            if found is None:
                continue
            if best is None or len(found) > len(best):
                best = found
        return best

    return None


def _merge_deepspeed_checkpoint(
    checkpoint_dir: Path,
    output_ckpt: Path,
    tag: Optional[str],
    exclude_frozen_parameters: bool,
) -> None:
    from lightning.pytorch.utilities.deepspeed import (
        convert_zero_checkpoint_to_fp32_state_dict,
    )

    output_ckpt.parent.mkdir(parents=True, exist_ok=True)
    fn = convert_zero_checkpoint_to_fp32_state_dict
    sig = inspect.signature(fn)
    kwargs: Dict[str, Any] = {
        "checkpoint_dir": str(checkpoint_dir),
        "output_file": str(output_ckpt),
    }
    if "tag" in sig.parameters:
        kwargs["tag"] = tag
    if "exclude_frozen_parameters" in sig.parameters:
        kwargs["exclude_frozen_parameters"] = exclude_frozen_parameters
    fn(**kwargs)


def _to_fp32_cpu_state_dict(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        if not isinstance(value, torch.Tensor):
            continue
        tensor = value.detach().cpu()
        if torch.is_floating_point(tensor):
            tensor = tensor.float()
        out[key] = tensor
    return out


def _load_checkpoint_with_pytorch_compat(path: Path) -> Any:
    """
    Load checkpoint across PyTorch versions.

    PyTorch 2.6+ defaults `weights_only=True`, which may fail for checkpoints
    containing python objects (e.g. functools.partial from DeepSpeed conversion).
    We first try the safe path, then fallback to `weights_only=False`.
    """
    load_kwargs: Dict[str, Any] = {"map_location": "cpu"}
    sig = inspect.signature(torch.load)
    supports_weights_only = "weights_only" in sig.parameters
    if not supports_weights_only:
        return torch.load(path, **load_kwargs)

    try:
        return torch.load(path, weights_only=True, **load_kwargs)
    except Exception as exc:
        msg = str(exc)
        retryable = (
            "Weights only load failed" in msg
            or "Unsupported global" in msg
            or "WeightsUnpickler" in msg
        )
        if not retryable:
            raise
        print(
            "[step2] torch.load(weights_only=True) failed; "
            "retrying with weights_only=False for trusted local checkpoint."
        )
        return torch.load(path, weights_only=False, **load_kwargs)


def _verify_strict_load(
    weights_path: Path,
    in_chans: int,
    *,
    local_hint_fusion: bool,
    local_hint_hidden_dim: int,
) -> None:
    import sys

    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from nav3r.eval.common import load_stream3r_weights
    from stream3r.models.stream3r import STream3R

    model = STream3R(
        in_chans=in_chans,
        local_hint_fusion=local_hint_fusion,
        local_hint_hidden_dim=local_hint_hidden_dim,
    )
    prefix, load_msg = load_stream3r_weights(model, str(weights_path), strict=True)
    print(
        f"[verify] strict load OK | prefix='{prefix}' "
        f"| missing={len(load_msg.missing_keys)} unexpected={len(load_msg.unexpected_keys)}"
    )


def main() -> None:
    args = parse_args()

    output_ckpt = Path(args.output_ckpt).resolve()
    output_safetensors = Path(args.output_safetensors).resolve()
    output_safetensors.parent.mkdir(parents=True, exist_ok=True)

    if args.checkpoint_dir is not None:
        checkpoint_dir = Path(args.checkpoint_dir).resolve()
        if not checkpoint_dir.exists():
            raise FileNotFoundError(f"checkpoint_dir not found: {checkpoint_dir}")
        print(f"[step1] merging deepspeed checkpoint from: {checkpoint_dir}")
        _merge_deepspeed_checkpoint(
            checkpoint_dir=checkpoint_dir,
            output_ckpt=output_ckpt,
            tag=args.tag,
            exclude_frozen_parameters=args.exclude_frozen_parameters,
        )
        source_ckpt = output_ckpt
        print(f"[step1] merged fp32 ckpt saved: {source_ckpt}")
    else:
        source_ckpt = Path(args.checkpoint_file).resolve()
        if not source_ckpt.exists():
            raise FileNotFoundError(f"checkpoint_file not found: {source_ckpt}")

    print(f"[step2] loading checkpoint: {source_ckpt}")
    obj = _load_checkpoint_with_pytorch_compat(source_ckpt)
    state_dict = _find_state_dict(obj)
    if state_dict is None:
        raise RuntimeError(
            "Cannot find a tensor-only state_dict in checkpoint. "
            "Please check checkpoint format."
        )

    fp32_state_dict = _to_fp32_cpu_state_dict(state_dict)
    if len(fp32_state_dict) == 0:
        raise RuntimeError("No tensors found for export.")

    save_file(fp32_state_dict, str(output_safetensors))
    print(
        f"[step2] fp32 safetensors saved: {output_safetensors} "
        f"(tensors={len(fp32_state_dict)})"
    )

    if args.verify_strict:
        print("[step3] running strict load verification ...")
        _verify_strict_load(
            output_safetensors,
            in_chans=args.in_chans,
            local_hint_fusion=args.local_hint_fusion,
            local_hint_hidden_dim=args.local_hint_hidden_dim,
        )

    size_mb = output_safetensors.stat().st_size / (1024 * 1024)
    print(f"[done] export finished | size={size_mb:.2f} MB")


if __name__ == "__main__":
    main()
