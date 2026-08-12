from __future__ import annotations

from typing import Any, Sequence

import h5py
import numpy as np

from .models import EpisodeResult, SourceVideo


COPY_CHUNK_BYTES = 8 * 1024 * 1024


def _copy_file_to_dataset(group: Any, video: SourceVideo) -> None:
    size = video.path.stat().st_size
    dataset = group.create_dataset(video.side, shape=(size,), dtype=np.uint8)

    offset = 0
    with video.path.open("rb") as file:
        while offset < size:
            block = file.read(min(COPY_CHUNK_BYTES, size - offset))
            if not block:
                raise RuntimeError(f"Unexpected EOF while reading {video.path}")

            array = np.frombuffer(block, dtype=np.uint8)
            dataset[offset : offset + array.size] = array
            offset += array.size

    dataset.attrs["container"] = "mp4"
    dataset.attrs["codec"] = "h264"
    dataset.attrs["source_name"] = video.path.name


def write_root_metadata(
    h5file: h5py.File,
    *,
    hz: float,
    dataset_type: str,
    arm_order: Sequence[str],
) -> None:
    h5file.create_dataset("hz", data=np.float32(hz), dtype=np.float32)
    string_dtype = h5py.string_dtype(encoding="utf-8")
    h5file.create_dataset("type", data=dataset_type, dtype=string_dtype)
    h5file.create_dataset("arm_order", data=list(arm_order), dtype=string_dtype)


def write_episode(h5file: h5py.File, result: EpisodeResult) -> None:
    if result.key in h5file:
        raise RuntimeError(f"Duplicate episode key: {result.key}")

    group = h5file.create_group(result.key)

    action_chunk_rows = min(max(1, result.action.shape[0]), 1024)
    group.create_dataset(
        "action",
        data=result.action,
        dtype=np.float32,
        chunks=(action_chunk_rows, result.action.shape[1]),
    )
    group.create_dataset(
        "video_index",
        data=result.video_index,
        dtype=np.int32,
        chunks=(
            min(max(1, result.video_index.shape[0]), 4096),
            result.video_index.shape[1],
        ),
    )

    video_group = group.create_group("video")
    for video in result.videos:
        _copy_file_to_dataset(video_group, video)
