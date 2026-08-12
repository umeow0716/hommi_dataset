from __future__ import annotations

import io
from typing import Any


class HDF5VideoFile(io.RawIOBase):
    """Seekable file-like view over a 1-D uint8 HDF5 video dataset."""

    def __init__(self, dataset: Any) -> None:
        super().__init__()
        if getattr(dataset, "ndim", None) != 1:
            raise ValueError("video dataset must be one-dimensional")
        self._dataset = dataset
        self._position = 0
        self._size = int(dataset.shape[0])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._position

    def read(self, size: int = -1) -> bytes:
        if self.closed:
            raise ValueError("I/O operation on closed HDF5VideoFile")
        if size is None or size < 0:
            end = self._size
        else:
            end = min(self._size, self._position + size)
        if end <= self._position:
            return b""

        data = self._dataset[self._position : end].tobytes()
        self._position = end
        return data

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if self.closed:
            raise ValueError("I/O operation on closed HDF5VideoFile")

        if whence == io.SEEK_SET:
            position = offset
        elif whence == io.SEEK_CUR:
            position = self._position + offset
        elif whence == io.SEEK_END:
            position = self._size + offset
        else:
            raise ValueError(f"invalid whence: {whence}")

        if position < 0:
            raise ValueError("negative seek position")
        self._position = position
        return self._position
