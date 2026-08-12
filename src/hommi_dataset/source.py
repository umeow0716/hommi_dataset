from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .models import EpisodeFiles, StreamTimes


def parse_timestamp(value: str) -> float:
    if not value:
        raise ValueError("Timestamp is empty")
    if value.endswith("Z"):
        value = f"{value[:-1]}+00:00"
    return datetime.fromisoformat(value).timestamp()


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return data


def find_one_file(
    directory: Path,
    predicate: Callable[[str], bool],
    description: str,
) -> Path:
    matches = sorted(
        path for path in directory.iterdir() if path.is_file() and predicate(path.name)
    )
    if not matches:
        raise ValueError(f"{description} not found in {directory}")
    if len(matches) > 1:
        names = ", ".join(path.name for path in matches)
        raise ValueError(f"Multiple {description}s found in {directory}: {names}")
    return matches[0]


def get_gripper_cal_dir(root: Path) -> Path:
    matches = sorted(
        path
        for path in root.iterdir()
        if path.is_dir() and "grippercalibration" in path.name.lower()
    )
    if not matches:
        raise ValueError(f"Gripper calibration directory not found in {root}")
    if len(matches) > 1:
        names = ", ".join(path.name for path in matches)
        raise ValueError(f"Multiple gripper calibration directories found in {root}: {names}")
    return matches[0]


def get_demonstration_dirs(root: Path) -> tuple[Path, ...]:
    directories = tuple(
        sorted(
            path
            for path in root.iterdir()
            if path.is_dir() and "demonstration" in path.name.lower()
        )
    )
    if not directories:
        raise ValueError(f"No demonstration directories found in {root}")
    return directories


def get_dataset_files(directory: Path, expected_side: str | None = None) -> EpisodeFiles:
    json_path = find_one_file(directory, lambda name: name.endswith(".json"), "JSON file")
    ultrawide_path = find_one_file(
        directory,
        lambda name: name.endswith("ultrawidergb.mp4"),
        "ultrawide RGB video",
    )
    rgb_path = find_one_file(
        directory,
        lambda name: (
            name.endswith("rgb.mp4")
            and not name.endswith("ultrawidergb.mp4")
            and not name.endswith("depthpreview.mp4")
        ),
        "main RGB video",
    )

    side = read_side_from_json(json_path)
    if expected_side is not None and side != expected_side:
        raise ValueError(f"Expected side {expected_side!r}, got {side!r} in {json_path}")

    return EpisodeFiles(
        directory=directory,
        side=side,
        rgb_path=rgb_path,
        ultrawide_path=ultrawide_path,
        json_path=json_path,
    )


def read_side_from_json(path: Path) -> str:
    side = load_json(path).get("side")
    if not isinstance(side, str) or not side:
        raise ValueError(f"Missing or invalid 'side' in {path}")
    return side.lower()


def stream_times_from_json(
    data: dict[str, Any],
    key: str,
    *,
    path: Path,
    frame_count: int | None = None,
) -> StreamTimes:
    raw_values = data.get(key)
    if not isinstance(raw_values, list):
        raise ValueError(f"Missing or invalid {key!r} in {path}")

    # iPhUMI stores lower-rate streams such as ultrawide RGB on the same
    # timeline as the ~60 Hz pose/main-RGB stream. Entries without a newly
    # captured frame are empty strings. The MP4 itself contains only the
    # non-empty captures, so its frame indices are 0, 1, 2, ... rather than
    # the positions of the timestamps in the sparse JSON array.
    times = np.asarray(
        [parse_timestamp(value) for value in raw_values if value],
        dtype=np.float64,
    )
    if times.size == 0:
        raise ValueError(f"No valid timestamps in {key!r} of {path}")

    if frame_count is not None:
        usable_count = min(times.size, frame_count)
        if usable_count == 0:
            raise ValueError(f"No usable frames for {key!r} in {path}")
        times = times[:usable_count]

    if np.any(np.diff(times) <= 0.0):
        raise ValueError(f"{key!r} timestamps are not strictly increasing in {path}")

    frame_indices = np.arange(times.size, dtype=np.int64)
    return StreamTimes(times=times, frame_indices=frame_indices)
