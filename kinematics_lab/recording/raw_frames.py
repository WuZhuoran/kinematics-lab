"""Uncompressed frames on disk: chunk files plus one Parquet index (decision 0011).

`chunk-000000.raw` and so on hold the pixels of consecutive frames back to back.
`frames.parquet` maps each frame's identity to its chunk and byte offset.
"""

import hashlib
from collections.abc import Buffer
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from kinematics_lab.capture.base import FramePacket
from kinematics_lab.storage import schemas

INDEX_NAME = "frames.parquet"
CHUNK_BYTES = 256 * 1024 * 1024


class RawFramesError(Exception):
    """Recorded frames are missing or damaged."""


@dataclass(frozen=True)
class FrameMeta:
    """Everything in a `FramePacket` except the pixels and the session and camera names."""

    frame_id: int
    timestamp_ns: int
    timestamp_source: str
    pixel_format: str
    shape: tuple[int, ...]
    device_frame_id: int | None
    device_timestamp_ns: int | None
    exposure_us: float | None
    gain_db: float | None

    @classmethod
    def of(cls, packet: FramePacket) -> "FrameMeta":
        """Describe `packet`."""
        return cls(
            frame_id=packet.frame_id,
            timestamp_ns=packet.timestamp_ns,
            timestamp_source=packet.timestamp_source,
            pixel_format=packet.pixel_format,
            shape=packet.image.shape,
            device_frame_id=packet.device_frame_id,
            device_timestamp_ns=packet.device_timestamp_ns,
            exposure_us=packet.exposure_us,
            gain_db=packet.gain_db,
        )


class RawFrameWriter:
    """Appends frames of one camera to chunk files and writes the index on `close()`.

    Args:
        directory: Existing, empty directory for the chunks and the index.
        session_id: Session name for the index.
        camera_id: Camera name for the index.
        chunk_bytes: Start a new chunk once the current one reaches this size.
    """

    def __init__(
        self, directory: Path, session_id: str, camera_id: str, chunk_bytes: int = CHUNK_BYTES
    ) -> None:
        self._directory = directory
        self._session_id = session_id
        self._camera_id = camera_id
        self._chunk_bytes = chunk_bytes
        self._columns: dict[str, list[Any]] = {name: [] for name in schemas.FRAMES.names}
        self._chunk: BinaryIO | None = None
        self._chunk_name = ""
        self._chunk_size = 0
        self._hash = hashlib.sha256()
        self._checksums: dict[str, str] = {}

    @property
    def frames(self) -> int:
        """Number of frames written so far."""
        return len(self._columns["frame_id"])

    def write(self, meta: FrameMeta, pixels: Buffer) -> None:
        """Append one frame. `pixels` holds the image in C order."""
        if self._chunk is None or self._chunk_size >= self._chunk_bytes:
            self._start_chunk()
        assert self._chunk is not None
        size = self._chunk.write(pixels)
        self._hash.update(pixels)
        previous = self._columns["frame_id"][-1] if self.frames else meta.frame_id - 1
        row = {
            "session_id": self._session_id,
            "camera_id": self._camera_id,
            "frame_id": meta.frame_id,
            "timestamp_ns": meta.timestamp_ns,
            "timestamp_source": meta.timestamp_source,
            "device_frame_id": meta.device_frame_id,
            "device_timestamp_ns": meta.device_timestamp_ns,
            "exposure_us": meta.exposure_us,
            "gain_db": meta.gain_db,
            "drop_before": meta.frame_id - previous - 1,
            "file_ref": self._chunk_name,
            "byte_offset": self._chunk_size,
            "height": meta.shape[0],
            "width": meta.shape[1],
            "channels": meta.shape[2] if len(meta.shape) == 3 else 1,
            "pixel_format": meta.pixel_format,
        }
        for name, value in row.items():
            self._columns[name].append(value)
        self._chunk_size += size

    def close(self) -> dict[str, str]:
        """Write the index and return the SHA-256 of every file by name."""
        self._end_chunk()
        index = self._directory / INDEX_NAME
        pq.write_table(pa.Table.from_pydict(self._columns, schema=schemas.FRAMES), index)
        with index.open("rb") as file:
            self._checksums[INDEX_NAME] = hashlib.file_digest(file, "sha256").hexdigest()
        return self._checksums

    def _start_chunk(self) -> None:
        self._end_chunk()
        self._chunk_name = f"chunk-{len(self._checksums):06d}.raw"
        # Unbuffered: frames are large, and nothing may sit in this process if it is killed.
        self._chunk = (self._directory / self._chunk_name).open("xb", buffering=0)
        self._chunk_size = 0
        self._hash = hashlib.sha256()

    def _end_chunk(self) -> None:
        if self._chunk is not None:
            self._chunk.close()
            self._checksums[self._chunk_name] = self._hash.hexdigest()
            self._chunk = None


class RawFrameReader:
    """Random access to the recorded frames of one camera, in recording order.

    Raises:
        RawFramesError: The directory has no readable index.
    """

    def __init__(self, directory: Path) -> None:
        self._directory = directory
        try:
            table = pq.read_table(directory / INDEX_NAME, schema=schemas.FRAMES)
        except (OSError, pa.ArrowInvalid) as error:
            raise RawFramesError(f"cannot read recorded frames in {directory}: {error}") from error
        self._rows: list[dict[str, Any]] = table.to_pylist()

    def __len__(self) -> int:
        return len(self._rows)

    @property
    def frame_ids(self) -> list[int]:
        """Original ID of every frame, increasing."""
        return [row["frame_id"] for row in self._rows]

    @property
    def timestamps_ns(self) -> list[int]:
        """Capture time of every frame."""
        return [row["timestamp_ns"] for row in self._rows]

    def read(self, index: int) -> FramePacket:
        """Return the frame at position `index` with its original identity.

        Raises:
            RawFramesError: The chunk is missing or shorter than the index says.
        """
        row = self._rows[index]
        shape: tuple[int, ...] = (row["height"], row["width"])
        if row["channels"] > 1:
            shape += (row["channels"],)
        path = self._directory / row["file_ref"]
        try:
            image = np.fromfile(
                path, np.uint8, count=int(np.prod(shape)), offset=row["byte_offset"]
            ).reshape(shape)
        except (OSError, ValueError) as error:
            raise RawFramesError(f"{path}: cannot read frame {row['frame_id']}: {error}") from error
        return FramePacket(
            session_id=row["session_id"],
            camera_id=row["camera_id"],
            frame_id=row["frame_id"],
            timestamp_ns=row["timestamp_ns"],
            timestamp_source=row["timestamp_source"],
            image=image,
            pixel_format=row["pixel_format"],
            device_frame_id=row["device_frame_id"],
            device_timestamp_ns=row["device_timestamp_ns"],
            exposure_us=row["exposure_us"],
            gain_db=row["gain_db"],
        )
