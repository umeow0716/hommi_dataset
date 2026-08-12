from __future__ import annotations

import concurrent.futures
import math
import multiprocessing
import os
import time
from pathlib import Path
from typing import Sequence

import h5py
import numpy as np

from .alignment import (
    build_action,
    common_sample_times,
    frame_indices_for_samples,
    prepare_arm_episode,
)
from .gripper import calibrate_gripper
from .models import ArmDataset, EpisodeArmJob, EpisodeJob, EpisodeResult, SourceVideo
from .source import (
    find_one_file,
    get_dataset_files,
    get_demonstration_dirs,
    get_gripper_cal_dir,
    read_side_from_json,
)
from .storage import write_episode, write_root_metadata


def _nproc() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def discover_arm_dataset(root: Path, *, tag_ids: tuple[int, int]) -> ArmDataset:
    root = root.expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Input directory does not exist: {root}")

    calibration_dir = get_gripper_cal_dir(root)
    calibration_json = find_one_file(
        calibration_dir,
        lambda name: name.endswith(".json"),
        "gripper calibration JSON file",
    )
    side = read_side_from_json(calibration_json)
    calibration_video = find_one_file(
        calibration_dir,
        lambda name: name.endswith("ultrawidergb.mp4"),
        "gripper calibration ultrawide RGB video",
    )
    calibration = calibrate_gripper(calibration_video, tag_ids=tag_ids)

    demonstrations = get_demonstration_dirs(root)
    for directory in demonstrations:
        files = get_dataset_files(directory)
        if files.side != side:
            raise ValueError(
                f"Mixed arm sides under {root}: calibration is {side!r}, "
                f"but {directory.name} is {files.side!r}"
            )

    return ArmDataset(
        root=root,
        side=side,
        calibration=calibration,
        demonstration_dirs=demonstrations,
    )


def episode_dir_sets(arms: Sequence[ArmDataset]) -> list[tuple[Path, ...]]:
    counts = [len(arm.demonstration_dirs) for arm in arms]
    if len(set(counts)) != 1:
        details = ", ".join(
            f"{arm.side}={len(arm.demonstration_dirs)}" for arm in arms
        )
        raise ValueError(
            "Dual-arm inputs must contain the same number of demonstrations; "
            f"got {details}"
        )
    return [arm.demonstration_dirs for arm in arms]


def _process_episode(job: EpisodeJob) -> EpisodeResult:
    started = time.perf_counter()
    prepared = []

    for arm in job.arms:
        files = get_dataset_files(arm.directory, expected_side=arm.side)
        prepared.append(
            prepare_arm_episode(
                files,
                arm.calibration,
                tag_ids=job.tag_ids,
            )
        )

    sample_times = common_sample_times(prepared, job.hz)
    for episode in prepared:
        pose_duration = float(episode.pose_times[-1] - episode.pose_times[0])
        rgb_duration = float(episode.rgb.times[-1] - episode.rgb.times[0])
        ultrawide_duration = float(
            episode.ultrawide_times[-1] - episode.ultrawide_times[0]
        )
        common_duration = float(sample_times[-1] - sample_times[0])
        print(
            f"  {job.key}/{episode.files.side}: "
            f"pose={pose_duration:.2f}s, rgb={rgb_duration:.2f}s, "
            f"ultrawide={ultrawide_duration:.2f}s, "
            f"common={common_duration:.2f}s, samples={sample_times.size}"
        )

    action = build_action(prepared, sample_times)
    video_index = np.stack(
        [frame_indices_for_samples(episode.rgb, sample_times) for episode in prepared],
        axis=-1,
    ).astype(np.int32, copy=False)

    videos = tuple(
        SourceVideo(side=arm.side, path=episode.files.rgb_path)
        for arm, episode in zip(job.arms, prepared, strict=True)
    )

    return EpisodeResult(
        index=job.index,
        key=job.key,
        arm_sides=tuple(arm.side for arm in job.arms),
        action=action,
        video_index=video_index,
        videos=videos,
        sample_count=int(sample_times.size),
        elapsed_seconds=time.perf_counter() - started,
    )


def build_hdf5(
    arms: Sequence[ArmDataset],
    output_path: Path,
    *,
    dataset_type: str,
    hz: float,
    tag_ids: tuple[int, int],
    worker_num: int,
) -> None:
    output_path = output_path.expanduser().resolve()
    if output_path.suffix == "":
        output_path = output_path.with_suffix(".hdf5")
    elif output_path.suffix.lower() not in {".h5", ".hdf5"}:
        raise ValueError("Output filename must end with .h5 or .hdf5")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    demo_sets = episode_dir_sets(arms)
    num_episodes = len(demo_sets[0])
    requested_workers = _nproc() if worker_num == 0 else worker_num
    worker_count = max(1, min(requested_workers, num_episodes))

    final_temp_path = output_path.with_name(f".{output_path.name}.tmp")
    final_temp_path.unlink(missing_ok=True)

    print(f"Writing {dataset_type} dataset at {hz:g} Hz")
    print(f"Arm order: {', '.join(arm.side for arm in arms)}")
    print(f"Episodes: {num_episodes}")
    print(f"Workers: {worker_count} (nproc: {_nproc()})")
    print("Main RGB: original H.264 MP4 byte copy")
    print(f"Output: {output_path}")

    jobs = [
        EpisodeJob(
            index=index,
            key=f"episode_{index + 1:03d}",
            arms=tuple(
                EpisodeArmJob(
                    side=arm.side,
                    calibration=arm.calibration,
                    directory=demo_sets[arm_index][index],
                )
                for arm_index, arm in enumerate(arms)
            ),
            hz=hz,
            tag_ids=tag_ids,
        )
        for index in range(num_episodes)
    ]

    started = time.perf_counter()
    try:
        with h5py.File(final_temp_path, "w") as h5file:
            write_root_metadata(
                h5file,
                hz=hz,
                dataset_type=dataset_type,
                arm_order=[arm.side for arm in arms],
            )

            if worker_count == 1:
                results = map(_process_episode, jobs)
                for completed, result in enumerate(results, start=1):
                    write_episode(h5file, result)
                    print(
                        f"[{completed}/{num_episodes}] {result.key}: "
                        f"{result.sample_count} samples, {result.elapsed_seconds:.2f}s"
                    )
            else:
                context = multiprocessing.get_context("spawn")
                with concurrent.futures.ProcessPoolExecutor(
                    max_workers=worker_count,
                    mp_context=context,
                ) as executor:
                    future_to_job = {
                        executor.submit(_process_episode, job): job for job in jobs
                    }
                    completed = 0
                    for future in concurrent.futures.as_completed(future_to_job):
                        result = future.result()
                        write_episode(h5file, result)
                        completed += 1
                        print(
                            f"[{completed}/{num_episodes}] {result.key}: "
                            f"{result.sample_count} samples, {result.elapsed_seconds:.2f}s"
                        )

        os.replace(final_temp_path, output_path)
    except BaseException:
        final_temp_path.unlink(missing_ok=True)
        raise

    print(f"Done in {time.perf_counter() - started:.2f}s.")


def validate_common_args(*, hz: float, worker_num: int) -> None:
    if not math.isfinite(hz) or not 0.0 < hz <= 60.0:
        raise ValueError("--hz must satisfy 0 < hz <= 60")
    if worker_num < 0 or worker_num > 256:
        raise ValueError("--worker-num must be between 0 and 256 (0 = nproc)")
