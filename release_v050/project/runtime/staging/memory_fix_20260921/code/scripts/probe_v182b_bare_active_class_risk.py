#!/usr/bin/env python3
"""Evaluate a frozen bare-frame (v182b) gate without changing the trainer.

Port of ``staging/v183_active_class_safe_20260823/scripts/
probe_v182_active_class_risk.py`` for the bare_frame program.  The trainer's
Phase-B mode starts from a zero gate and exposes no option to reload an
already selected Phase-B checkpoint, so this wrapper replaces only the
Phase-B configuration callback: it applies the ordinary trainable-boundary
configuration and then copies the exact selected gate tensors in.  The
trainer, split, forward, causal evaluator and metrics remain unchanged.

Intended for a one-step, effectively zero-learning-rate audit whose useful
artifact is ``final_causal_records.jsonl`` (conditions baseline / correct /
ptv3_backbone_zero on the held-out confirmation scenes of the BARE on-policy
capture).  ``scripts/build_v182b_deployment_provenance.py`` turns those
records into the bare-frame v183 mechanism report.

Bare-frame guards (fail closed): the wrapper refuses ``--shared-task-adapter``
/ ``--shared-task-report`` in the trainer arguments and refuses a gate
checkpoint that carries a shared task-adapter identity.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import runpy
import sys
from typing import Any

import torch

FORBIDDEN_TRAINER_FLAGS = (
    "--shared-task-adapter",
    "--shared-task-report",
    "--allow-user-approved-shared-task-ground-shortfall",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gate-checkpoint", type=Path, required=True, help="selected Phase-B bare gate adapter (best_adapter_v182b.pt / best_adapter_v182.pt)")
    parser.add_argument("--trainer", type=Path, required=True, help="scripts/train_mtu3d_ptv3_pretrained_ranker_fusion_v44.py of the bare_frame staging copy")
    parser.add_argument("trainer_args", nargs=argparse.REMAINDER, help="trainer CLI after --; must use a v182b gate fusion mode and no shared task adapter")
    args = parser.parse_args()
    if args.trainer_args[:1] == ["--"]:
        args.trainer_args = args.trainer_args[1:]
    if not args.trainer_args:
        parser.error("trainer arguments are required after --")
    for flag in FORBIDDEN_TRAINER_FLAGS:
        if any(arg == flag or arg.startswith(flag + "=") for arg in args.trainer_args):
            parser.error(f"bare-frame probe forbids {flag} (no v132 anywhere)")
    return args


def main() -> None:
    args = parse_args()
    if not args.gate_checkpoint.is_file() or not args.trainer.is_file():
        raise FileNotFoundError("v182b checkpoint or trainer is missing")

    from nav3r.integration import mtu3d_ptv3_layer34_quality_gate_v182 as v182

    accepted_schemas = {
        v182.V182_ADAPTER_SCHEMA,
        v182.V182_ADAPTER_SCHEMA.replace("/v182", "/v182b"),
    }
    payload: dict[str, Any] = torch.load(
        args.gate_checkpoint, map_location="cpu", weights_only=False
    )
    if payload.get("schema") not in accepted_schemas:
        raise RuntimeError("diagnostic requires a selected v182/v182b Phase-B adapter")
    if payload.get("shared_task_adapter_sha256") is not None:
        raise RuntimeError("bare-frame probe refuses a gate that carries a shared task adapter")
    state = payload.get("state_dict")
    if not isinstance(state, dict) or not state:
        raise RuntimeError("v182b gate checkpoint has no state_dict")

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
                "v182b diagnostic gate topology drifted: "
                f"missing={sorted(expected - set(state))[:4]}, "
                f"unexpected={sorted(set(state) - expected)[:4]}"
            )
        with torch.no_grad():
            for name in sorted(expected):
                value = torch.as_tensor(state[name])
                if value.shape != named[name].shape:
                    raise RuntimeError(f"v182b gate tensor shape drifted: {name}")
                named[name].copy_(
                    value.to(device=named[name].device, dtype=named[name].dtype)
                )
        report = dict(report)
        report["diagnostic_loaded_selected_gate"] = True
        report["diagnostic_gate_checkpoint_sha256"] = sha256(args.gate_checkpoint)
        report["diagnostic_gate_best_step"] = int(payload.get("best_step", -1))
        report["diagnostic_reference_frame"] = "bare_mtu3d"
        report["diagnostic_shared_task_adapter_sha256"] = None
        return report

    v182.configure_v182_gate_training = configure_and_load
    sys.argv = [str(args.trainer), *args.trainer_args]
    runpy.run_path(str(args.trainer), run_name="__main__")


if __name__ == "__main__":
    main()
