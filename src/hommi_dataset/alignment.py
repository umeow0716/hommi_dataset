from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import numpy.typing as npt

from .gripper import normalized_gripper_values, video_frame_count
from .models import EpisodeFiles, GripperCalibration, PreparedArmEpisode, StreamTimes
from .source import load_json, parse_timestamp, stream_times_from_json
from .utils import iphone15_pro_camera_to_tcp, transform_matrix_to_pose7d


def pose_data(
    data: dict[str, Any],
    path: Path,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float32]]:
    raw_times = data.get("poseTimes")
    raw_transforms = data.get("poseTransforms")
    if not isinstance(raw_times, list) or not isinstance(raw_transforms, list):
        raise ValueError(f"Missing poseTimes/poseTransforms in {path}")

    pose_times = np.asarray([parse_timestamp(value) for value in raw_times], dtype=np.float64)
    transforms = np.asarray(raw_transforms, dtype=np.float32)

    if pose_times.size < 2:
        raise ValueError(f"At least two pose samples are required in {path}")
    if transforms.shape != (pose_times.size, 4, 4):
        raise ValueError(
            f"poseTransforms shape mismatch in {path}: "
            f"expected ({pose_times.size}, 4, 4), got {transforms.shape}"
        )
    if np.any(np.diff(pose_times) <= 0.0):
        raise ValueError(f"poseTimes are not strictly increasing in {path}")

    # HoMMI trains on the gripper TCP pose, not the raw ARKit main-camera pose.
    # Apply the same default iPhone 15 Pro main-camera -> TCP extrinsic used by
    # the upstream HoMMI iPhone pipeline before converting to xyz + quaternion.
    tcp_transforms = iphone15_pro_camera_to_tcp(transforms)
    return pose_times, transform_matrix_to_pose7d(tcp_transforms)


def prepare_arm_episode(
    files: EpisodeFiles,
    calibration: GripperCalibration,
    *,
    tag_ids: tuple[int, int],
) -> PreparedArmEpisode:
    data = load_json(files.json_path)
    pose_times, poses7d = pose_data(data, files.json_path)

    rgb = stream_times_from_json(
        data,
        "rgbTimes",
        path=files.json_path,
    )

    ultrawide_count = video_frame_count(files.ultrawide_path)
    ultrawide = stream_times_from_json(
        data,
        "ultrawideRGBTimes",
        path=files.json_path,
        frame_count=ultrawide_count,
    )
    gripper_values = normalized_gripper_values(
        files.ultrawide_path,
        ultrawide,
        calibration,
        tag_ids=tag_ids,
    )
    if gripper_values.size < 2:
        raise ValueError(f"At least two gripper samples are required in {files.json_path}")

    return PreparedArmEpisode(
        files=files,
        pose_times=pose_times,
        poses7d=poses7d,
        rgb=rgb,
        ultrawide_times=ultrawide.times,
        gripper_values=gripper_values,
    )


def _slerp_wxyz(
    q0: npt.NDArray[np.float32],
    q1: npt.NDArray[np.float32],
    alpha: npt.NDArray[np.float64],
) -> npt.NDArray[np.float32]:
    q0f = q0.astype(np.float64, copy=False)
    q1f = q1.astype(np.float64, copy=True)

    dot = np.sum(q0f * q1f, axis=-1)
    negative = dot < 0.0
    q1f[negative] *= -1.0
    dot = np.clip(np.abs(dot), -1.0, 1.0)

    result = np.empty_like(q0f)
    nearly_same = dot > 0.9995

    if np.any(nearly_same):
        a = alpha[nearly_same, None]
        result[nearly_same] = (1.0 - a) * q0f[nearly_same] + a * q1f[nearly_same]

    different = ~nearly_same
    if np.any(different):
        theta_0 = np.arccos(dot[different])
        theta = theta_0 * alpha[different]
        sin_theta_0 = np.sin(theta_0)
        s0 = np.sin(theta_0 - theta) / sin_theta_0
        s1 = np.sin(theta) / sin_theta_0
        result[different] = s0[:, None] * q0f[different] + s1[:, None] * q1f[different]

    result /= np.maximum(np.linalg.norm(result, axis=-1, keepdims=True), 1e-12)
    return result.astype(np.float32)


def sample_poses(
    pose_times: npt.NDArray[np.float64],
    poses7d: npt.NDArray[np.float32],
    sample_times: npt.NDArray[np.float64],
) -> npt.NDArray[np.float32]:
    upper = np.searchsorted(pose_times, sample_times, side="right")
    upper = np.clip(upper, 1, pose_times.size - 1)
    lower = upper - 1

    t0 = pose_times[lower]
    t1 = pose_times[upper]
    alpha = np.clip((sample_times - t0) / (t1 - t0), 0.0, 1.0)

    position = (
        poses7d[lower, :3].astype(np.float64) * (1.0 - alpha[:, None])
        + poses7d[upper, :3].astype(np.float64) * alpha[:, None]
    ).astype(np.float32)
    quaternion = _slerp_wxyz(poses7d[lower, 3:7], poses7d[upper, 3:7], alpha)
    return np.concatenate([position, quaternion], axis=-1)


def common_sample_times(
    episodes: Sequence[PreparedArmEpisode],
    hz: float,
) -> npt.NDArray[np.float64]:
    start_time = max(episode.valid_start_time for episode in episodes)
    end_time = min(episode.valid_end_time for episode in episodes)
    if end_time < start_time:
        sides = ", ".join(episode.files.side for episode in episodes)
        raise ValueError(f"No overlapping data window for sides: {sides}")

    count = int(math.floor((end_time - start_time) * hz + 1e-9)) + 1
    sample_times = start_time + np.arange(count, dtype=np.float64) / hz
    return sample_times[sample_times <= end_time + 1e-9]


def build_action(
    episodes: Sequence[PreparedArmEpisode],
    sample_times: npt.NDArray[np.float64],
) -> npt.NDArray[np.float32]:
    parts: list[npt.NDArray[np.float32]] = []
    for episode in episodes:
        pose = sample_poses(episode.pose_times, episode.poses7d, sample_times)
        gripper = np.interp(
            sample_times,
            episode.ultrawide_times,
            episode.gripper_values.astype(np.float64),
        ).astype(np.float32)[:, None]
        parts.append(np.concatenate([pose, gripper], axis=-1))
    return np.concatenate(parts, axis=-1).astype(np.float32, copy=False)


def frame_indices_for_samples(
    stream: StreamTimes,
    sample_times: npt.NDArray[np.float64],
) -> npt.NDArray[np.int32]:
    positions = np.searchsorted(stream.times, sample_times, side="right") - 1
    positions = np.clip(positions, 0, stream.times.size - 1)
    return stream.frame_indices[positions].astype(np.int32)
