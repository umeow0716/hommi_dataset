from __future__ import annotations

import numpy as np
import numpy.typing as npt


# HoMMI / iPhUMI default extrinsic for the iPhone 15 Pro gripper mount.
# Geometrically this is I_T_TCP: the TCP pose expressed in the ARKit main-camera
# frame. ARKit uses x right, y up, z toward the user; the gripper TCP uses x
# right, y down, z away from the user. The translation is in metres.
IPHONE15_PRO_TCP_OFFSET_FROM_MAIN_CAMERA = np.array(
    [0.0, -0.083, -0.231], dtype=np.float32
)

IPHONE15_PRO_I_T_TCP = np.array(
    [
        [1.0, 0.0, 0.0, IPHONE15_PRO_TCP_OFFSET_FROM_MAIN_CAMERA[0]],
        [0.0, -1.0, 0.0, IPHONE15_PRO_TCP_OFFSET_FROM_MAIN_CAMERA[1]],
        [0.0, 0.0, -1.0, IPHONE15_PRO_TCP_OFFSET_FROM_MAIN_CAMERA[2]],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float32,
)


def iphone15_pro_camera_to_tcp(
    transforms: npt.NDArray[np.float32],
) -> npt.NDArray[np.float32]:
    """Convert ARKit ``W_T_I`` main-camera poses to HoMMI ``W_T_TCP``.

    This intentionally uses HoMMI's iPhone 15 Pro mount calibration as the
    project-wide default, regardless of which iPhone model produced the source
    recording. A different physical phone/mount should eventually replace
    ``IPHONE15_PRO_I_T_TCP`` with a calibrated extrinsic, but keeping one fixed
    default preserves a deterministic dataset contract.
    """
    value = np.asarray(transforms, dtype=np.float32)
    if value.shape[-2:] != (4, 4):
        raise ValueError(f"Expected shape (..., 4, 4), got {value.shape}")
    return np.matmul(value, IPHONE15_PRO_I_T_TCP).astype(np.float32, copy=False)


def transform_matrix_to_pose7d(
    transform: npt.NDArray[np.float32],
) -> npt.NDArray[np.float32]:
    """Convert [..., 4, 4] transforms to [x, y, z, qw, qx, qy, qz]."""
    transform = np.asarray(transform)
    if transform.shape[-2:] != (4, 4):
        raise ValueError(f"Expected shape (..., 4, 4), got {transform.shape}")

    position = transform[..., :3, 3]
    r = transform[..., :3, :3]

    r00, r01, r02 = r[..., 0, 0], r[..., 0, 1], r[..., 0, 2]
    r10, r11, r12 = r[..., 1, 0], r[..., 1, 1], r[..., 1, 2]
    r20, r21, r22 = r[..., 2, 0], r[..., 2, 1], r[..., 2, 2]

    qw = 0.5 * np.sqrt(np.maximum(0.0, 1.0 + r00 + r11 + r22))
    qx = 0.5 * np.sqrt(np.maximum(0.0, 1.0 + r00 - r11 - r22))
    qy = 0.5 * np.sqrt(np.maximum(0.0, 1.0 - r00 + r11 - r22))
    qz = 0.5 * np.sqrt(np.maximum(0.0, 1.0 - r00 - r11 + r22))

    qx = np.copysign(qx, r21 - r12)
    qy = np.copysign(qy, r02 - r20)
    qz = np.copysign(qz, r10 - r01)

    quaternion = np.stack([qw, qx, qy, qz], axis=-1)
    quaternion /= np.maximum(np.linalg.norm(quaternion, axis=-1, keepdims=True), 1e-12)

    return np.concatenate([position, quaternion], axis=-1).astype(np.float32, copy=False)
