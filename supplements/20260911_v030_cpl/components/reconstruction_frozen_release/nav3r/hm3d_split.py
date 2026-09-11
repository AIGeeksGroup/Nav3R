from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


def read_scene_list(path: Optional[str]) -> Optional[List[str]]:
    """Read a newline-delimited scene manifest, rejecting duplicate entries."""
    if path is None:
        return None
    manifest = Path(path)
    if not manifest.is_file():
        raise FileNotFoundError(f"Scene manifest not found: {manifest}")
    scenes = [
        line.strip()
        for line in manifest.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    duplicates = sorted({scene for scene in scenes if scenes.count(scene) > 1})
    if duplicates:
        raise ValueError(f"Duplicate scenes in {manifest}: {duplicates}")
    if not scenes:
        raise ValueError(f"Scene manifest is empty: {manifest}")
    return scenes


def choose_scene_subset(
    available_scenes: Sequence[str],
    *,
    include_scenes: Optional[Iterable[str]] = None,
    exclude_scenes: Optional[Iterable[str]] = None,
) -> List[str]:
    """Return an ordered, validated scene subset without train/validation leakage."""
    available = list(available_scenes)
    available_set = set(available)
    include = None if include_scenes is None else set(include_scenes)
    exclude = set() if exclude_scenes is None else set(exclude_scenes)

    unknown_include = sorted((include or set()) - available_set)
    unknown_exclude = sorted(exclude - available_set)
    if unknown_include or unknown_exclude:
        raise ValueError(
            "Scene manifest contains names absent from the requested HM3D split: "
            f"include={unknown_include}, exclude={unknown_exclude}"
        )
    overlap = sorted((include or set()) & exclude)
    if overlap:
        raise ValueError(f"Scenes cannot be both included and excluded: {overlap}")

    selected = [
        scene
        for scene in available
        if (include is None or scene in include) and scene not in exclude
    ]
    if not selected:
        raise ValueError("Scene filtering removed every HM3D scene")
    return selected


def filter_hm3d_cached_index(
    *,
    scenes: Sequence[str],
    sceneids: Sequence[int],
    images: Sequence[str],
    start_img_ids: Sequence[int],
    scene_img_list: Sequence[Sequence[int]],
    selected_scenes: Sequence[str],
) -> Tuple[List[str], List[int], List[str], List[int], List[List[int]]]:
    """Remap a cached HM3D index after selecting whole scenes.

    HM3D cache arrays use global image ids. Filtering only ``scenes`` would make
    those ids inconsistent, so this function rebuilds all five linked arrays.
    """
    scene_to_old_idx = {scene: idx for idx, scene in enumerate(scenes)}
    missing = sorted(set(selected_scenes) - set(scene_to_old_idx))
    if missing:
        raise ValueError(f"Selected scenes are absent from cached index: {missing}")

    starts = set(int(idx) for idx in start_img_ids)
    out_scenes: List[str] = []
    out_sceneids: List[int] = []
    out_images: List[str] = []
    out_start_ids: List[int] = []
    out_scene_img_list: List[List[int]] = []

    for new_scene_idx, scene in enumerate(selected_scenes):
        old_scene_idx = scene_to_old_idx[scene]
        old_image_ids = [int(idx) for idx in scene_img_list[old_scene_idx]]
        new_image_ids: List[int] = []
        for old_image_id in old_image_ids:
            if not (0 <= old_image_id < len(images)):
                raise ValueError(
                    f"Cached image id {old_image_id} is out of range for scene {scene}"
                )
            if int(sceneids[old_image_id]) != old_scene_idx:
                raise ValueError(
                    f"Cached scene id mismatch for image {old_image_id} in {scene}"
                )
            new_image_id = len(out_images)
            new_image_ids.append(new_image_id)
            out_images.append(str(images[old_image_id]))
            out_sceneids.append(new_scene_idx)
            if old_image_id in starts:
                out_start_ids.append(new_image_id)
        out_scenes.append(scene)
        out_scene_img_list.append(new_image_ids)

    if not out_start_ids:
        raise ValueError("Selected scenes contain no valid sequence start positions")
    return (
        out_scenes,
        out_sceneids,
        out_images,
        out_start_ids,
        out_scene_img_list,
    )


def select_length_stratified_validation(
    scene_frame_counts: Dict[str, int],
    *,
    val_count: int,
    seed: str,
) -> Tuple[List[str], List[str]]:
    """Choose one deterministic scene from each frame-count stratum."""
    if val_count < 1:
        raise ValueError("val_count must be positive")
    if val_count >= len(scene_frame_counts):
        raise ValueError("val_count must be smaller than the number of scenes")
    if any(count < 2 for count in scene_frame_counts.values()):
        raise ValueError("Every scene must contain at least two frames")

    ordered = sorted(scene_frame_counts, key=lambda name: (scene_frame_counts[name], name))
    selected: List[str] = []
    total = len(ordered)
    for stratum in range(val_count):
        start = stratum * total // val_count
        end = (stratum + 1) * total // val_count
        candidates = ordered[start:end]
        chosen = min(
            candidates,
            key=lambda name: hashlib.sha256(
                f"{seed}\0{name}".encode("utf-8")
            ).hexdigest(),
        )
        selected.append(chosen)

    validation = sorted(selected)
    validation_set = set(validation)
    training = sorted(name for name in scene_frame_counts if name not in validation_set)
    return training, validation


def scene_manifest_sha256(scenes: Sequence[str]) -> str:
    payload = "".join(f"{scene}\n" for scene in scenes).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
