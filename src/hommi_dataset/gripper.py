from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt

cv2.setNumThreads(1)

from .models import GripperCalibration, StreamTimes


@lru_cache(maxsize=1)
def _aruco_detector() -> cv2.aruco.ArucoDetector:
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    return cv2.aruco.ArucoDetector(dictionary)


def marker_pixel_distance_gray(
    gray: npt.NDArray[np.uint8],
    tag_id_a: int,
    tag_id_b: int,
) -> float | None:
    corners, ids, _ = _aruco_detector().detectMarkers(gray)
    if ids is None:
        return None

    centers: dict[int, npt.NDArray[np.float32]] = {}
    for marker_corners, marker_id in zip(corners, ids.ravel(), strict=True):
        centers[int(marker_id)] = marker_corners.reshape(4, 2).mean(axis=0)

    if tag_id_a not in centers or tag_id_b not in centers:
        return None
    return float(np.linalg.norm(centers[tag_id_a] - centers[tag_id_b]))


def _open_video(path: Path) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    return capture


def video_frame_count(path: Path) -> int:
    capture = _open_video(path)
    try:
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        capture.release()
    if count <= 0:
        raise RuntimeError(f"Invalid frame count for {path}")
    return count


def read_gripper_distances(
    path: Path,
    *,
    tag_ids: tuple[int, int],
    limit: int | None = None,
) -> npt.NDArray[np.float64]:
    capture = _open_video(path)
    values: list[float] = []

    try:
        while limit is None or len(values) < limit:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            distance = marker_pixel_distance_gray(gray, tag_ids[0], tag_ids[1])
            values.append(np.nan if distance is None else distance)
    finally:
        capture.release()

    if not values:
        raise ValueError(f"No frames decoded from {path}")
    return np.asarray(values, dtype=np.float64)


def interpolate_missing(
    values: npt.NDArray[np.float64],
    sample_points: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    values = values.copy()
    valid = np.isfinite(values)
    if not np.any(valid):
        raise ValueError("No valid gripper marker detections")
    if not np.all(valid):
        values[~valid] = np.interp(sample_points[~valid], sample_points[valid], values[valid])
    return values


def calibrate_gripper(
    video_path: Path,
    *,
    tag_ids: tuple[int, int],
) -> GripperCalibration:
    distances = read_gripper_distances(video_path, tag_ids=tag_ids)
    valid = distances[np.isfinite(distances)]
    if valid.size == 0:
        raise ValueError(f"No valid marker distances found in calibration video {video_path}")

    min_distance = float(valid.min())
    max_distance = float(valid.max())
    if max_distance - min_distance <= 1e-6:
        raise ValueError(
            f"Invalid gripper calibration range: min={min_distance:.3f}, max={max_distance:.3f}"
        )

    print(
        f"Calibrated {video_path.name}: {min_distance:.2f} -> {max_distance:.2f} px "
        f"({valid.size}/{distances.size} valid)"
    )
    return GripperCalibration(min_distance=min_distance, max_distance=max_distance)


def normalized_gripper_values(
    video_path: Path,
    stream: StreamTimes,
    calibration: GripperCalibration,
    *,
    tag_ids: tuple[int, int],
) -> npt.NDArray[np.float32]:
    last_required_frame = int(stream.frame_indices[-1])
    all_distances = read_gripper_distances(
        video_path,
        tag_ids=tag_ids,
        limit=last_required_frame + 1,
    )
    if all_distances.size <= last_required_frame:
        raise ValueError(
            f"Ultrawide video ended before frame {last_required_frame} in {video_path}"
        )

    distances = all_distances[stream.frame_indices]
    distances = interpolate_missing(distances, stream.times)
    values = (
        (distances - calibration.min_distance)
        / (calibration.max_distance - calibration.min_distance)
    )
    return np.clip(values, 0.0, 1.0).astype(np.float32)
