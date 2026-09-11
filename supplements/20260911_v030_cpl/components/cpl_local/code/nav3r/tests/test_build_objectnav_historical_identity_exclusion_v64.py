from __future__ import annotations

import json
from pathlib import Path
import sys

from scripts.build_objectnav_historical_identity_exclusion_v64 import main


def test_historical_manifest_records_identity_only_without_reading_metrics(
    tmp_path: Path, monkeypatch,
) -> None:
    dataset = tmp_path / "dataset"
    content = dataset / "val" / "content"
    content.mkdir(parents=True)
    for scene in ("scene_a", "scene_b"):
        (content / f"{scene}.json.gz").write_bytes(b"unused")
    records = tmp_path / "records"
    records.mkdir()
    source = records / "records_old.jsonl"
    source.write_text(
        "\n".join(
            json.dumps(
                {
                    "identity_sha256": token * 64,
                    "scene_id": scene,
                    "success_025m": metric,
                }
            )
            for token, scene, metric in (
                ("a", "scene_a", 0.0),
                ("b", "scene_b", 1.0),
            )
        )
        + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "manifest.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "manifest",
            "--record-root",
            str(records),
            "--dataset-root",
            str(dataset),
            "--output",
            str(output),
        ],
    )
    main()
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["navigation_metrics_read_or_used"] is False
    assert report["historically_touched_identity_count"] == 2
    assert report["all_official_validation_scenes_historically_touched"] is True
    assert {row["scene_id"] for row in report["episodes"]} == {
        "scene_a",
        "scene_b",
    }
