from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict

import torch


def _find_state_dict(payload: Any) -> tuple[Dict[str, torch.Tensor], str]:
    if not isinstance(payload, dict):
        raise TypeError(f"Expected a dict checkpoint, got {type(payload).__name__}")
    for key in ("model_state_dict", "state_dict", "model", "module"):
        value = payload.get(key)
        if isinstance(value, dict) and value and all(
            isinstance(tensor, torch.Tensor) for tensor in value.values()
        ):
            return value, key
    if payload and all(isinstance(tensor, torch.Tensor) for tensor in payload.values()):
        return payload, "<root>"
    raise ValueError("No tensor state_dict found in checkpoint.")


def inspect_checkpoint(checkpoint_path: str) -> Dict[str, Any]:
    path = Path(checkpoint_path).expanduser().resolve()
    payload = torch.load(path, map_location="cpu", weights_only=True)
    state_dict, container = _find_state_dict(payload)

    dtype_counts: Counter[str] = Counter()
    prefix_counts: Counter[str] = Counter()
    parameter_count = 0
    tensor_examples = []
    prefix_examples: Dict[str, list[Dict[str, Any]]] = {}
    for key, tensor in state_dict.items():
        parameter_count += int(tensor.numel())
        dtype_counts[str(tensor.dtype)] += 1
        prefix = key.split(".", 1)[0]
        prefix_counts[prefix] += 1
        if len(tensor_examples) < 40:
            tensor_examples.append(
                {
                    "key": key,
                    "shape": list(tensor.shape),
                    "dtype": str(tensor.dtype),
                }
            )
        examples = prefix_examples.setdefault(prefix, [])
        if len(examples) < 3:
            examples.append(
                {
                    "key": key,
                    "shape": list(tensor.shape),
                    "dtype": str(tensor.dtype),
                }
            )

    public_policy_prefixes = ("backbone", "policy_head", "reasoning_head")
    public_prefix_hits = {
        prefix: prefix_counts.get(prefix, 0) for prefix in public_policy_prefixes
    }
    state_keys = set(state_dict)
    architecture_signals = {
        "has_clip_text_encoder": any(
            key.startswith("txt_encoder.model.text_model.") for key in state_keys
        ),
        "has_unified_encoder": any(
            key.startswith("unified_encoder.") for key in state_keys
        ),
        "has_frontier_embedding": "frontier_embedding.weight" in state_keys,
        "has_grounding_head": any(key.startswith("ground_head.") for key in state_keys),
        "has_decision_head": any(key.startswith("decision_head.") for key in state_keys),
    }
    return {
        "checkpoint": str(path),
        "file_size_bytes": path.stat().st_size,
        "state_dict_container": container,
        "tensor_count": len(state_dict),
        "parameter_count": parameter_count,
        "estimated_fp32_size_bytes": parameter_count * 4,
        "dtype_counts": dict(dtype_counts),
        "top_prefix_counts": dict(prefix_counts.most_common(30)),
        "tensor_examples": tensor_examples,
        "prefix_examples": prefix_examples,
        "public_github_policy_compatibility": {
            "public_class": "navr1.models.policy.NavR1Policy",
            "expected_top_prefixes": list(public_policy_prefixes),
            "checkpoint_prefix_hits": public_prefix_hits,
            "matches_by_prefix": any(public_prefix_hits.values()),
            "strict_load_possible": all(public_prefix_hits.values()),
            "requires_matching_architecture_source": not all(
                public_prefix_hits.values()
            ),
        },
        "architecture_signals": architecture_signals,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Safely inspect the public Nav-R1 checkpoint")
    parser.add_argument("checkpoint")
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    report = inspect_checkpoint(args.checkpoint)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
