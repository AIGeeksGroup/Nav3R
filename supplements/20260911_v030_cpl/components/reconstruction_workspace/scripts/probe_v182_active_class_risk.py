#!/usr/bin/env python3
"""Evaluate a frozen v182 gate without changing the training implementation.

The v182 trainer normally starts Phase B from a zero gate and therefore does
not expose a CLI option for reloading an already selected Phase-B checkpoint.
This diagnostic wrapper replaces only the Phase-B configuration callback: it
first applies the ordinary trainable-boundary configuration and then loads the
exact selected gate tensors.  The underlying trainer, data split, model
forward, causal evaluator, and metric code remain unchanged.

The wrapper is intended for a one-step, effectively zero-learning-rate audit.
The resulting training report is not an efficacy checkpoint; the useful
artifact is ``final_causal_records.jsonl`` generated from the loaded frozen
gate on official HM3D train/held-out-train states.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import runpy
import sys
from typing import Any

import torch


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate-checkpoint", type=Path, required=True)
    parser.add_argument("--trainer", type=Path, required=True)
    parser.add_argument("trainer_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.trainer_args[:1] == ["--"]:
        args.trainer_args = args.trainer_args[1:]
    if not args.trainer_args:
        parser.error("trainer arguments are required after --")
    return args


def main() -> None:
    args = parse_args()
    if not args.gate_checkpoint.is_file() or not args.trainer.is_file():
        raise FileNotFoundError("v182 checkpoint or trainer is missing")

    from nav3r.integration import mtu3d_ptv3_layer34_quality_gate_v182 as v182

    payload: dict[str, Any] = torch.load(
        args.gate_checkpoint, map_location="cpu", weights_only=False
    )
    if payload.get("schema") != v182.V182_ADAPTER_SCHEMA:
        raise RuntimeError("diagnostic requires a selected v182 Phase-B adapter")
    state = payload.get("state_dict")
    if not isinstance(state, dict) or not state:
        raise RuntimeError("v182 gate checkpoint has no state_dict")

    original_configure = v182.configure_v182_gate_training

    def configure_and_load(system):
        report = original_configure(system)
        named = dict(system.named_parameters())
        expected = {
            name
            for name in named
            if name.startswith("point_memory_adapter.")
            and v182._is_quality_gate_parameter(name)
        }
        if set(state) != expected:
            raise RuntimeError(
                "v182 diagnostic gate topology drifted: "
                f"missing={sorted(expected - set(state))[:4]}, "
                f"unexpected={sorted(set(state) - expected)[:4]}"
            )
        with torch.no_grad():
            for name in sorted(expected):
                value = torch.as_tensor(state[name])
                if value.shape != named[name].shape:
                    raise RuntimeError(f"v182 gate tensor shape drifted: {name}")
                named[name].copy_(
                    value.to(device=named[name].device, dtype=named[name].dtype)
                )
        report = dict(report)
        report["diagnostic_loaded_selected_gate"] = True
        report["diagnostic_gate_checkpoint_sha256"] = sha256(
            args.gate_checkpoint
        )
        report["diagnostic_gate_best_step"] = int(payload.get("best_step", -1))
        return report

    v182.configure_v182_gate_training = configure_and_load
    sys.argv = [str(args.trainer), *args.trainer_args]
    runpy.run_path(str(args.trainer), run_name="__main__")


if __name__ == "__main__":
    main()
