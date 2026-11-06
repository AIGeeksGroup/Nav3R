"""Matched point-write control for the bare_frame E5 panel.

Adapted from publication/physbench_objectnav_legacy_writeoff66_20260915_r1/
writeoff_control.py (sha256 98b9838079bc...).  The hook sits on the v182
layer3->4 fusion module.  With ``disabled=True`` (arm ``writeoff_new``) every
upstream computation (ZPlusM, PTv3, candidate-local memory, quality gate) is
retained and only the added layer3->4 update is zeroed by returning the
original candidate query.  With ``disabled=False`` the hook only observes and
returns ``None`` so the exact original v182 output is left untouched.

No labels, outcomes or target coordinates are read.
"""
import json
import math
from pathlib import Path

import torch


class WriteControl:
    def __init__(self, system, disabled=False):
        self.disabled = bool(disabled)
        self.calls = 0
        self.nonzero_calls = 0
        self.last = None
        self.last_max = 0.0
        self.max_applied = 0.0
        self.max_source = 0.0
        self.handle = system.point_memory_adapter.fusion.register_forward_hook(self.hook)

    def hook(self, module, inputs, proposed):
        query = inputs[0]
        assert torch.is_tensor(proposed) and proposed.shape == query.shape
        assert torch.isfinite(proposed).all() and torch.isfinite(query).all()
        source_max = float((proposed.detach() - query.detach()).abs().max())
        assert math.isfinite(source_max)
        result = query if self.disabled else proposed
        applied = float((result.detach() - query.detach()).abs().max())
        if self.disabled:
            assert torch.equal(result, query) and applied == 0.0
        self.calls += 1
        self.nonzero_calls += int(applied > 0.0)
        self.last_max = applied
        self.max_applied = max(self.max_applied, applied)
        self.max_source = max(self.max_source, source_max)
        self.last = dict(
            disabled=self.disabled,
            source_write_max=source_max,
            applied_write_max=applied,
            total_forward_calls=self.calls,
            intervention=(
                "return input query after computing the original frozen v182b forward"
                if self.disabled
                else "observe only; original output returned unchanged"
            ),
        )
        # Returning None leaves the exact original output unchanged.
        return query if self.disabled else None

    def snapshot(self):
        return dict(
            disabled=self.disabled,
            calls=self.calls,
            nonzero_calls=self.nonzero_calls,
            last_max=self.last_max,
            max_applied=self.max_applied,
            max_source=self.max_source,
        )

    def log(self, path, *, identity, decision, output, baseline):
        row = dict(
            schema="nav3r-bare-frame-matched-writeoff/v1",
            identity_sha256=identity,
            decision_index=int(decision),
            fusion=self.last,
            decision_exact_baseline=bool(
                torch.equal(output["decision_logits"], baseline["decision_logits"])
            ),
            ground_exact_baseline=bool(
                torch.equal(output["ground_logits"], baseline["ground_logits"])
            ),
            accept_point=bool(output.get("nav3r_v183_accept_point_branch", False)),
        )
        if self.disabled:
            assert self.max_applied == 0.0
        with Path(path).open("a") as f:
            f.write(json.dumps(row) + "\n")
