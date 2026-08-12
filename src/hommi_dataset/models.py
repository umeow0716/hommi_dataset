from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True)
class GripperCalibration:
    min_distance: float
    max_distance: float


@dataclass(frozen=True)
class ArmDataset:
    root: Path
    side: str
    calibration: GripperCalibration
    demonstration_dirs: tuple[Path, ...]


@dataclass(frozen=True)
class EpisodeFiles:
    directory: Path
    side: str
    rgb_path: Path
    ultrawide_path: Path
    json_path: Path


@dataclass(frozen=True)
class StreamTimes:
    times: npt.NDArray[np.float64]
    frame_indices: npt.NDArray[np.int64]


@dataclass(frozen=True)
class PreparedArmEpisode:
    files: EpisodeFiles
    pose_times: npt.NDArray[np.float64]
    poses7d: npt.NDArray[np.float32]
    rgb: StreamTimes
    ultrawide_times: npt.NDArray[np.float64]
    gripper_values: npt.NDArray[np.float32]

    @property
    def valid_start_time(self) -> float:
        return max(
            float(self.pose_times[0]),
            float(self.rgb.times[0]),
            float(self.ultrawide_times[0]),
        )

    @property
    def valid_end_time(self) -> float:
        return min(
            float(self.pose_times[-1]),
            float(self.rgb.times[-1]),
            float(self.ultrawide_times[-1]),
        )


@dataclass(frozen=True)
class SourceVideo:
    side: str
    path: Path


@dataclass(frozen=True)
class EpisodeArmJob:
    side: str
    calibration: GripperCalibration
    directory: Path


@dataclass(frozen=True)
class EpisodeJob:
    index: int
    key: str
    arms: tuple[EpisodeArmJob, ...]
    hz: float
    tag_ids: tuple[int, int]


@dataclass(frozen=True)
class EpisodeResult:
    index: int
    key: str
    arm_sides: tuple[str, ...]
    action: npt.NDArray[np.float32]
    video_index: npt.NDArray[np.int32]
    videos: tuple[SourceVideo, ...]
    sample_count: int
    elapsed_seconds: float
