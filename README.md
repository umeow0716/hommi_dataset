# hommi-dataset

Convert HoMMI/FastUMI-style iPhone demonstrations into one HDF5 dataset.
Main RGB H.264 MP4 files are copied into HDF5 unchanged; only timestamp-aligned
frame indices and actions are generated. Raw ARKit main-camera poses are converted
to gripper TCP poses with HoMMI's default iPhone 15 Pro ``I_T_TCP`` extrinsic
before actions are sampled.

## Install

```bash
uv sync
```

## Build

```bash
# single arm, 20 Hz, worker count defaults to nproc
uv run hommi-dataset PickAndPlace -o pick_and_place.hdf5

# explicit workers
uv run hommi-dataset PickAndPlace --worker-num 16 -o pick_and_place.hdf5

# dual arm; stored order is left, right
uv run hommi-dataset PickAndPlaceLeft PickAndPlaceRight \
  --type dual-arm --worker-num 16 -o pick_and_place_dual.hdf5
```

## HDF5 layout

```text
hz                  float32
type                str
arm_order           str[A]
episode_001/
  action             float32[N, A*8]
  video_index        int32[N, A]
  video/
    left             uint8[original_mp4_bytes]
    right            uint8[original_mp4_bytes]   # dual-arm only
```

Each 8-D action is `[x, y, z, qw, qx, qy, qz, gripper]`, where the pose is the
gripper TCP pose (`W_T_TCP`), not the raw ARKit iPhone camera pose. The current
default uses HoMMI's iPhone 15 Pro main-camera-to-TCP extrinsic for every input.
`video_index[t, arm]` points to the original 60 FPS MP4 frame corresponding to
dataset timestep `t`.

The embedded MP4 datasets are not recompressed by HDF5. Use
`hommi_dataset.reader.HDF5VideoFile` as a seekable file-like view when decoding
with TorchCodec during training.
