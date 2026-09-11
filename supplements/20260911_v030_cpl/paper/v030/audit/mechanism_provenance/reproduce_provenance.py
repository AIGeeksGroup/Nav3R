"""Extract existing mechanism audit records and reproduce Prox SR statistics.

This reads archived results only. It performs no navigation or model inference.
The extracted records are chain-audit projections, not complete rollout records.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np


OUT = Path(__file__).resolve().parent
ROOT = next(p for p in OUT.parents if (p / "nav3r").is_dir())
BASE = ROOT / "publication/objectnav_v187_v189_v191_cpl_20260901"
SOURCES = {
    "final_chain_audit_log": BASE / "results/mechanism66_final_20260905/formal_finalize_mechanism66_r11.log",
    "selection": BASE / "configs/v187_cpl_val36_balanced66.json",
    "published_analysis": BASE / "results/mechanism66_final_20260905/analysis_cpl66.json",
    "analysis_implementation": BASE / "scripts/analyze_cpl66.py",
    "chain_audit_implementation": BASE / "code/scripts/audit_objectnav_v26_ggf_chain.py",
}
MODE_LABELS = {
    "pre_ptv3_axis_scramble": "coordinate",
    "raw_rgbd_ptv3": "raw_rgbd",
    "ptv3_backbone_zero": "ptv3_zero",
}
ORDER = [
    "baseline", "correct", "coordinate", "raw_rgbd", "ptv3_zero",
    "semantic_zero", "semantic_shuffle", "wrong_scene_1", "wrong_scene_2",
    "wrong_scene_3",
]


def write_json(name: str, value: object) -> None:
    (OUT / name).write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    text = SOURCES["final_chain_audit_log"].read_text(encoding="utf-8")
    selection = json.loads(SOURCES["selection"].read_text(encoding="utf-8"))
    published = json.loads(SOURCES["published_analysis"].read_text(encoding="utf-8"))
    expected = {row["identity_sha256"] for row in selection["episodes"]}
    decoder = json.JSONDecoder()
    pos = 0
    audits = {}
    extracted = []
    while pos < len(text):
        match = re.search(r"(?m)^\{", text[pos:])
        if match is None:
            break
        start = pos + match.start()
        try:
            obj, end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            pos = start + 1
            continue
        pos = end
        if not isinstance(obj, dict) or not obj.get("records") or "expected_control_mode" not in obj:
            continue
        mode = obj["expected_control_mode"]
        label = (
            "baseline" if obj["expected_policy"] == "mtu3d_baseline" else "correct"
        ) if mode == "none" else MODE_LABELS.get(mode, mode)
        assert label not in audits, label
        assert obj["status"] == "passed", label
        assert obj["mtu3d_025m_requires_stop"] is False, label
        rows = obj["records"]
        indexed = {row["identity_sha256"]: row for row in rows}
        assert len(rows) == len(indexed) == 66, label
        assert set(indexed) == expected, label
        flag_offset = text.find('"mtu3d_025m_requires_stop": false', start, end)
        assert flag_offset >= start
        audits[label] = {
            "source_block_start_line": text.count("\n", 0, start) + 1,
            "requires_stop_false_source_line": text.count("\n", 0, flag_offset) + 1,
            "status": obj["status"],
            "expected_policy": obj["expected_policy"],
            "expected_control_mode": mode,
            "mtu3d_025m_requires_stop": False,
            "rows": indexed,
        }
        for row in rows:
            marker = '"identity_sha256": "' + row["identity_sha256"] + '"'
            offset = text.find(marker, start, end)
            assert offset >= start
            extracted.append({
                "condition": label,
                "source_identity_line": text.count("\n", 0, offset) + 1,
                **row,
            })
    assert list(audits) == ORDER
    assert len(extracted) == 660
    summaries = {}
    for label, audit in audits.items():
        rows = audit["rows"]
        grouped = defaultdict(list)
        for row in rows.values():
            grouped[row["scene_id"]].append(float(row["success_025m"]))
        values = {scene: mean(v) for scene, v in sorted(grouped.items())}
        assert len(values) == 36
        episode_mean = mean(float(row["success_025m"]) for row in rows.values())
        assert episode_mean == published["summaries"][label]["success_025m"]
        summaries[label] = {
            "episode_count": len(rows),
            "scene_count": len(values),
            "scene_episode_counts": {scene: len(v) for scene, v in sorted(grouped.items())},
            "endpoint_success_count": sum(float(row["success_025m"]) for row in rows.values()),
            "stop010_success_count": sum(float(row["success_010m"]) for row in rows.values()),
            "prox025_episode_weighted": episode_mean,
            "prox025_equal_scene_weighted": mean(values.values()),
            "prox025_scene_means": values,
        }
    comparisons = {}
    for control_index, label in enumerate(x for x in ORDER if x != "correct"):
        grouped = defaultdict(list)
        for identity, row in audits["correct"]["rows"].items():
            control = audits[label]["rows"][identity]
            assert row["scene_id"] == control["scene_id"]
            grouped[row["scene_id"]].append(float(row["success_025m"]) - float(control["success_025m"]))
        scene_values = np.asarray([mean(v) for _, v in sorted(grouped.items())], dtype=np.float64)
        seed = 2026082400 + 100 * control_index + 1
        rng = np.random.default_rng(seed)
        choices = rng.integers(0, len(scene_values), size=(100_000, len(scene_values)))
        ci = np.quantile(scene_values[choices].mean(axis=1), [0.025, 0.975])
        original = published["comparisons"]["correct_vs_" + label]
        expected_ci = original["scene_cluster_bootstrap_ci95"]["success_025m"]
        assert np.array_equal(ci, expected_ci), label
        comparisons["correct_vs_" + label] = {
            "episode_weighted_difference": original["benefit_point_estimate"]["success_025m"],
            "equal_scene_weighted_difference": float(scene_values.mean()),
            "equal_scene_weighted_ci95": ci.tolist(),
            "equal_scene_weighted_difference_percentage_points": float(scene_values.mean() * 100),
            "equal_scene_weighted_ci95_percentage_points": (ci * 100).tolist(),
            "bootstrap_samples": 100_000,
            "bootstrap_seed": seed,
            "exactly_reproduces_archived_ci": True,
        }
    source_manifest = {
        key: {
            "path": str(path.resolve()),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "bytes": path.stat().st_size,
        } for key, path in SOURCES.items()
    }
    evidence = {
        label: {key: value for key, value in audit.items() if key != "rows"}
        for label, audit in audits.items()
    }
    write_json("source_manifest.json", source_manifest)
    write_json("archived_chain_audit_records_660.json", {
        "record_kind": "Archived chain-audit projections; not full rollout records",
        "source": source_manifest["final_chain_audit_log"],
        "records": extracted,
    })
    write_json("metric_semantics_evidence.json", {
        "confirmed_endpoint_definition": "final_dtg_m <= 0.25, without a STOP requirement",
        "evidence": evidence,
        "chain_audit_implementation_evidence_lines": [61, 64, 66, 67, 68, 70, 384, 385, 388, 390, 391, 395],
        "stop_called_available_in_extracted_records": False,
        "final_dtg_available_in_extracted_records": False,
        "spl_available_in_extracted_records": False,
        "all_proximity_successes_also_stopped": "Not established by these archived projections",
    })
    write_json("prox025_scene_weighted_reproduction.json", {
        "metric": "Prox@0.25m (archived success_025m field)",
        "condition_count": 10,
        "record_count": 660,
        "all_ten_identity_sets_match_selection": True,
        "all_nine_sr_confidence_intervals_exactly_reproduced": True,
        "summaries": summaries,
        "comparisons": comparisons,
        "limitations": [
            "No new navigation episodes or model inference were performed.",
            "Do not call these endpoint values STOP-aware without a separate complete STOP audit.",
            "SPL and SoftSPL scene-weighted point estimates cannot be recovered from these projections.",
        ],
    })
    lines = [
        "# Mechanism66 metric provenance",
        "",
        "This audit extracts 660 existing chain-audit projections (10 conditions, 66 matched identities, 36 scenes) and reproduces the archived Prox@0.25m scene bootstrap. It performs no navigation or model inference.",
        "",
        "The final chain audit explicitly records `mtu3d_025m_requires_stop: false` for all ten conditions. Its implementation recomputes `success_025m` as `final_dtg_m <= 0.25` (lines 61–70), verifies SR/SPL against that definition (lines 384–391), and checks the stored non-STOP flag (line 395). Therefore the confirmed metric names are Prox/ProxSPL, not StopSR/StopSPL.",
        "",
        "The projections contain identity, scene, success010/025, and geometric audit counts. They do not contain `stop_called`, final DTG, SPL, or SoftSPL. This audit does not assume that every proximity success also stopped and does not fabricate scene-weighted SPL estimates.",
        "",
        "All ten identity sets match the selection exactly. There are six scenes with one episode and thirty with two. All nine SR intervals reproduce the archived analysis exactly using its original seeds and 100,000 bootstrap draws.",
        "",
        "For correct minus coordinate corruption: the episode-weighted difference is 12.12 percentage points; the equally scene-weighted difference is 11.11 points, with 95% CI [1.39, 20.83].",
        "",
        "Reproduce with `python reproduce_provenance.py` from this directory (requires NumPy). Outputs are written only into this directory.",
        "",
        "## Source hashes",
        "",
    ]
    for key, info in source_manifest.items():
        lines += [f"- `{key}`: `{info['path']}`", f"  SHA-256: `{info['sha256']}`"]
    lines += ["", "## Final-log non-STOP evidence", "", "| Condition | Log block starts | `requires_stop: false` line |", "|---|---:|---:|"]
    for label, audit in evidence.items():
        lines.append(f"| {label} | {audit['source_block_start_line']} | {audit['requires_stop_false_source_line']} |")
    lines += ["", "## Reproduced scene-weighted SR contrasts", "", "All values below are correct minus comparator, in percentage points.", "", "| Comparator | Episode weighted | Scene weighted | Scene-mean 95% CI |", "|---|---:|---:|---:|"]
    for key, values in comparisons.items():
        lo, hi = values["equal_scene_weighted_ci95_percentage_points"]
        lines.append(f"| {key.removeprefix('correct_vs_')} | {100 * values['episode_weighted_difference']:.6f} | {values['equal_scene_weighted_difference_percentage_points']:.6f} | [{lo:.6f}, {hi:.6f}] |")
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"records": len(extracted), "conditions": len(audits), "exact_ci_reproductions": len(comparisons), "output_directory": str(OUT)}))


if __name__ == "__main__":
    main()
