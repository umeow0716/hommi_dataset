from __future__ import annotations

import numpy as np
import numpy.typing as npt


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
