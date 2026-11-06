"""E7 bare-route driver wrapper: package-pinned runner snapshot + five anchored, flag-gated changes.

The runner text is the package SNAPSHOT pinned/scripts/run_mtu3d_objectnav_ab.py (a byte copy of
scripts/run_mtu3d_objectnav_ab.py of the bare_frame staging code root taken when the package was
generated; its SHA is pinned in package_config.json and preregistration.json, so later staging
edits cannot change what a preregistered package executes).  The text is mutated in memory and
executed (same pattern as worker_entry.py); nothing on disk is rewritten.  Every change is
reachable only with NAV3R_E7_BARE_ROUTE=1 and the bare policy:

  1. ``--capture-training-root`` on split=val is admitted for the BARE policy only (the unmodified
     runner restricts causal cache capture to the official train split because it was written for
     training-data collection).  The capture itself is the unchanged E2 path: the worker receives
     ``--capture-training-cache`` and a per-decision ``training_cache_path``.
  2. The after-decision geodesic training teacher (official goal viewpoints) is NOT computed: E7's
     only label is the official semantic-instance GT computed by the separate evaluator after the
     routes.  ``causal_training_teacher`` stays None and teacher_labels.jsonl is never written.
  3. After every natural decision the v2 long-history row is appended (``long_history_support.write_row``:
     action count, slot, stage, observation pose hash; ``paired_support.write_evaluation_row``).
  4. The worker is told to capture EVERY natural decision (``--maximum-training-cache-decisions 0``;
     the train-collection default caps caches at 20 per episode, which would drop late-slot states).
  5. A 64-action budget is admitted for the engineering smoke (NAV3R_LONG_HISTORY_RUN_KIND=smoke);
     the formal run keeps the byte-bound 500-action rule.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True  # never write __pycache__ into the pre-existing v2 / staging directories
P = Path(__file__).resolve().parent
CFG = json.loads((P / "package_config.json").read_text(encoding="utf-8"))
C = Path(CFG["code_root"])
source = P / "pinned/scripts/run_mtu3d_objectnav_ab.py"
assert hashlib.sha256(source.read_bytes()).hexdigest() == CFG["code_sha256"]["scripts/run_mtu3d_objectnav_ab.py"], "pinned runner snapshot drifted"
assert os.environ.get("NAV3R_E7_BARE_ROUTE") == "1"
RUN_KIND = os.environ["NAV3R_LONG_HISTORY_RUN_KIND"]
assert RUN_KIND in ("smoke", "formal")
sys.path.insert(0, str(C))
sys.path.insert(0, str(P))
import e7_support  # noqa: E402

e7_support.import_v2()
e7_support.verify_launch_critical()
text = source.read_text(encoding="utf-8")


def once(text, anchor, replacement):
    assert text.count(anchor) == 1, anchor[:120]
    return text.replace(anchor, replacement)


# 1. admit the bare policy's shadow capture on the val manifest
text = once(text, '    if args.capture_training_root is not None:\n        if args.split != "train":\n            raise ValueError(\n                "causal cache capture is allowed only on the official train split"\n            )\n',
            '    if args.capture_training_root is not None:\n'
            '        if os.environ.get("NAV3R_E7_BARE_ROUTE") == "1":\n'
            '            if not (\n'
            '                args.task == "objectnav"\n'
            '                and args.split == "val"\n'
            '                and args.policy == "mtu3d_baseline"\n'
            '                and args.task_adapter is None\n'
            '                and args.adapter_report is None\n'
            '                and args.candidate_local_control_mode == "none"\n'
            '                and not args.allow_v171_on_policy_training_capture\n'
            '                and not args.allow_v177_bounded_source_training_capture\n'
            '                and not args.allow_objectnav_chain_smoke\n'
            '                and not args.enable_v183_active_class_safe\n'
            '                and not args.shared_counterfactual_audit_v152\n'
            '                and not args.allow_v182b_bare_adapter\n'
            '                and not args.v182b_pipeline_smoke_only\n'
            '                and args.initial_scan_turns == 12\n'
            '            ):\n'
            '                raise ValueError("E7 bare-route capture requires ObjectNav val, mtu3d_baseline, no adapters, no controls, 12 scan turns")\n'
            '        elif args.split != "train":\n'
            '            raise ValueError(\n'
            '                "causal cache capture is allowed only on the official train split"\n'
            '            )\n')

# 2. no geodesic teacher on the val routes (semantic GT is computed after the routes, elsewhere)
text = once(text, '                if (\n                    args.capture_training_root is not None\n                    and capture is not None\n                    and bool(capture.get("saved"))\n                ):\n',
            '                if (\n                    args.capture_training_root is not None\n                    and capture is not None\n                    and bool(capture.get("saved"))\n                    and os.environ.get("NAV3R_E7_BARE_ROUTE") != "1"\n                ):\n')

# 3. the v2 long-history row after every natural decision
text = once(text, '                causal_training_teacher = None\n                capture = target_decision["details"].get(\n',
            '                from long_history_support import write_row\n'
            '                write_row(out=args.output_root, selected=selected, decision_index=decision_index,\n'
            '                    details=target_decision["details"], action_count=len(action_trace),\n'
            '                    actions=action_trace, pose=history_pose[-1])\n'
            '                causal_training_teacher = None\n                capture = target_decision["details"].get(\n')

# 4. capture EVERY natural decision (the worker default caps train-collection caches at 20 per episode;
#    late-slot states of the 500-action routes need the unlimited legacy behaviour = 0)
text = once(text, '                *(\n                    ["--capture-training-cache"]\n                    if args.capture_training_root is not None\n                    else []\n                ),\n',
            '                *(\n                    ["--capture-training-cache"]\n'
            '                    + (["--maximum-training-cache-decisions", "0"] if os.environ.get("NAV3R_E7_BARE_ROUTE") == "1" else [])\n'
            '                    if args.capture_training_root is not None\n                    else []\n                ),\n')

# 5. smoke budget
text = once(text, '        if args.max_steps != 500 and not args.allow_objectnav_chain_smoke:\n',
            '        if args.max_steps != 500 and not args.allow_objectnav_chain_smoke and not (\n'
            '            os.environ.get("NAV3R_E7_BARE_ROUTE") == "1"\n'
            '            and os.environ.get("NAV3R_LONG_HISTORY_RUN_KIND") == "smoke"\n'
            '            and args.max_steps == 64\n'
            '        ):\n')

if RUN_KIND == "formal":
    assert "--max-steps" in sys.argv and sys.argv[sys.argv.index("--max-steps") + 1] == "500"
exec(compile(text, str(source), "exec"), dict(__name__="__main__", __file__=str(source)))
