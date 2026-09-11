"""Read-only summary of a v171 report/checkpoint for v172 source auditing."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch


report_path = Path(sys.argv[1])
checkpoint_path = Path(sys.argv[2])
report = json.loads(report_path.read_text(encoding="utf-8"))
payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
report_keys = (
    "schema",
    "status",
    "adapter_path",
    "adapter_sha256",
    "mtu3d_stage2_checkpoint_sha256",
    "sonata_checkpoint_sha256",
    "shared_task_adapter_sha256",
    "shared_task_report_sha256",
    "fusion_mode",
    "formal_validation_touched",
    "best_step",
    "seed",
)
print(json.dumps({key: report.get(key) for key in report_keys}, indent=2))
print(json.dumps({
    "checkpoint_keys": sorted(payload),
    "schema": payload.get("schema"),
    "state_dict_count": len(payload.get("state_dict", {})),
    "state_dict_keys": sorted(payload.get("state_dict", {})),
    "mtu3d_stage2_checkpoint_sha256": payload.get(
        "mtu3d_stage2_checkpoint_sha256"
    ),
    "sonata_checkpoint_sha256": payload.get("sonata_checkpoint_sha256"),
    "shared_task_adapter_sha256": payload.get("shared_task_adapter_sha256"),
    "shared_task_report_sha256": payload.get("shared_task_report_sha256"),
}, indent=2))
