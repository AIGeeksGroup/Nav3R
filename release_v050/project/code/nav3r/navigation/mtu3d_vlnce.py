"""Official VLN-CE prompt, teacher, and metric helpers."""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping

import numpy as np

try:  # The official VLN-CE configuration sets NDTW.FDTW=True.
    from fastdtw import fastdtw as _fastdtw
except ImportError:  # pragma: no cover - exercised by minimal local test envs
    _fastdtw = None


def vlnce_instruction_text(episode: Mapping[str, Any]) -> str:
    instruction = episode.get("instruction")
    if isinstance(instruction, Mapping):
        for key in ("instruction_text", "text"):
            if instruction.get(key):
                return str(instruction[key]).strip()
    if isinstance(instruction, str) and instruction.strip():
        return instruction.strip()
    for key in ("instruction_text", "instruction"):
        value = episode.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    raise RuntimeError("VLN-CE episode has no instruction text")


def vlnce_reference_path(episode: Mapping[str, Any]) -> list[list[float]]:
    path = episode.get("reference_path")
    if not path:
        raise RuntimeError("VLN-CE episode has no reference_path")
    result = [[float(value) for value in point] for point in path]
    if any(len(point) != 3 for point in result):
        raise ValueError("VLN-CE reference_path points must be XYZ triples")
    return result


def vlnce_ndtw_ground_truth(
    payload: Mapping[str, Any], episode_id: str | int
) -> list[list[float]]:
    """Read the official dense ``*_gt.json.gz`` trajectory for one episode.

    ``episode.reference_path`` contains the sparse Matterport nav-graph nodes.
    VLN-CE's nDTW measure instead indexes the separately released dense GT
    trajectory by episode id, so the two artifacts must never be substituted.
    """

    key = str(episode_id)
    row = payload.get(key)
    if not isinstance(row, Mapping) or not row.get("locations"):
        raise RuntimeError(f"VLN-CE nDTW GT has no locations for episode {key}")
    locations = [[float(value) for value in point] for point in row["locations"]]
    if any(len(point) != 3 for point in locations):
        raise ValueError("VLN-CE nDTW GT locations must be XYZ triples")
    return locations


def _deduplicate_consecutive_positions(
    trajectory: Iterable[Iterable[float]],
) -> np.ndarray:
    raw = np.asarray(list(trajectory), dtype=np.float64).reshape(-1, 3)
    keep = np.ones(len(raw), dtype=bool)
    if len(raw) > 1:
        # Match the official measure's exact Python-list equality check: turn
        # actions at an unchanged position do not append another location.
        keep[1:] = np.any(raw[1:] != raw[:-1], axis=1)
    return raw[keep]


def trajectory_dtw_distance(
    trajectory: Iterable[Iterable[float]], reference: Iterable[Iterable[float]]
) -> float:
    """Exact DTW with VLN-CE's Euclidean cost and duplicate-position rule."""

    predicted = _deduplicate_consecutive_positions(trajectory)
    target = np.asarray(list(reference), dtype=np.float64).reshape(-1, 3)
    if not len(predicted) or not len(target):
        raise ValueError("DTW requires non-empty predicted and reference paths")
    previous = np.full(len(target) + 1, np.inf, dtype=np.float64)
    previous[0] = 0.0
    for point in predicted:
        current = np.full(len(target) + 1, np.inf, dtype=np.float64)
        for index, reference_point in enumerate(target, start=1):
            cost = float(np.linalg.norm(point - reference_point))
            current[index] = cost + min(
                previous[index], current[index - 1], previous[index - 1]
            )
        previous = current
    return float(previous[-1])


def official_vlnce_fastdtw_distance(
    trajectory: Iterable[Iterable[float]],
    reference: Iterable[Iterable[float]],
    *,
    require_fastdtw: bool,
) -> tuple[float, str]:
    """Use VLN-CE's default fastdtw metric, with an explicit test fallback."""

    predicted = _deduplicate_consecutive_positions(trajectory)
    target = np.asarray(list(reference), dtype=np.float64).reshape(-1, 3)
    if not len(predicted) or not len(target):
        raise ValueError("DTW requires non-empty predicted and reference paths")
    if _fastdtw is None:
        if require_fastdtw:
            raise RuntimeError(
                "official VLN-CE nDTW requires fastdtw because NDTW.FDTW=True"
            )
        return trajectory_dtw_distance(predicted, target), "exact_dtw_test_fallback"
    distance, _ = _fastdtw(
        predicted,
        target,
        dist=lambda a, b: float(np.linalg.norm(np.asarray(b) - np.asarray(a))),
    )
    return float(distance), "fastdtw_official_default"


def official_vlnce_metrics(
    *,
    initial_dtg_m: float,
    final_dtg_m: float,
    path_length_m: float,
    stop_called: bool,
    success_distance_m: float,
    trajectory: Iterable[Iterable[float]],
    reference_path: Iterable[Iterable[float]],
    oracle_min_dtg_m: float,
    require_fastdtw: bool = False,
) -> dict[str, Any]:
    reference = list(reference_path)
    success = float(bool(stop_called) and final_dtg_m < success_distance_m)
    spl = success * initial_dtg_m / max(initial_dtg_m, path_length_m, 1.0e-12)
    dtw, dtw_method = official_vlnce_fastdtw_distance(
        trajectory,
        reference,
        require_fastdtw=require_fastdtw,
    )
    ndtw = math.exp(-dtw / max(len(reference) * success_distance_m, 1.0e-12))
    return {
        "success": success,
        "spl": float(spl),
        "soft_spl": float(
            max(0.0, 1.0 - final_dtg_m / max(initial_dtg_m, 1.0e-12))
            * initial_dtg_m
            / max(initial_dtg_m, path_length_m, 1.0e-12)
        ),
        "oracle_success": float(oracle_min_dtg_m < success_distance_m),
        "dtw": float(dtw),
        "ndtw_method": dtw_method,
        "ndtw": float(ndtw),
        "sdtw": float(success * ndtw),
    }


def select_vlnce_teacher_candidate(
    *,
    candidate_real_object_mask: Iterable[bool],
    candidate_goal_geodesic_m: Iterable[float],
) -> dict[str, Any] | None:
    real = [bool(value) for value in candidate_real_object_mask]
    distances = [float(value) for value in candidate_goal_geodesic_m]
    finite = [index for index, value in enumerate(distances) if math.isfinite(value)]
    if not finite:
        return None
    target = min(finite, key=lambda index: (distances[index], index))
    return {
        "target_candidate_index": int(target),
        "decision_label": int(real[target]),
        "target_candidate_geodesic_m": float(distances[target]),
    }
