"""Record one session: consent, disk space, frames, manifest."""

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from shutil import disk_usage

from kinematics_lab.capture.base import (
    CameraInfo,
    CameraSettings,
    CameraSource,
    CaptureError,
    Clock,
    EndOfStream,
    FramePacket,
    host_monotonic_ns,
    opened,
)
from kinematics_lab.monitoring.health import HealthLog, HealthSampler
from kinematics_lab.monitoring.session_log import session_log
from kinematics_lab.recording.disk_space import check_free_space, required_bytes
from kinematics_lab.recording.manifest import (
    CameraRecord,
    FileRecord,
    Movement,
    SessionManifest,
    SoftwareRecord,
)
from kinematics_lab.recording.recorder import (
    BUFFER_BYTES,
    Recorder,
    RecorderError,
    RecorderResult,
    RecordingOverrunError,
)
from kinematics_lab.storage import session_layout
from kinematics_lab.storage.consent import require_consent

logger = logging.getLogger(__name__)

RESERVE_BYTES = 1_000_000_000
"""Recording stops cleanly when less than this is free."""


@dataclass(frozen=True)
class SessionPlan:
    """What the operator asked to record."""

    data_root: Path
    session_id: str
    consent_id: str
    movement: Movement
    max_duration_s: float
    camera_distance_m: float | None = None
    camera_height_m: float | None = None
    settings_profile: str | None = None


@dataclass(frozen=True)
class RecordedSession:
    """A finished recording. `manifest.status` says whether it ended as planned."""

    directory: Path
    manifest: SessionManifest
    recorder: RecorderResult


def record_session(
    source: CameraSource,
    settings: CameraSettings,
    plan: SessionPlan,
    *,
    uses: frozenset[str] = frozenset({"recording"}),
    on_frame: Callable[[FramePacket], None] | None = None,
    stop: threading.Event | None = None,
    clock: Clock = host_monotonic_ns,
    buffer_bytes: int = BUFFER_BYTES,
) -> RecordedSession:
    """Record every frame of `source` until the time is up, it ends or `stop` is set.

    A camera failure, a full recording buffer or a nearly full disk ends the
    recording early; the frames stored so far are kept and the manifest says
    `failed` with the reason.

    Args:
        source: Camera or replay source whose packets carry `plan.session_id`.
        settings: Requested camera settings.
        plan: What to record and for how long.
        uses: What the consent must cover.
        on_frame: Called with each frame once it is queued for the disk, for
            example `LiveQueue.put`. It must not block.
        stop: Set it to end the recording early.
        clock: Monotonic clock for the duration, in nanoseconds.
        buffer_bytes: Memory for frames waiting for the disk.

    Raises:
        ConsentError: Consent doesn't cover `uses`. The camera is not opened.
        DiskSpaceError: The planned duration doesn't fit on the disk.
        CaptureError: The camera can't be opened.
    """
    started = datetime.now(UTC)
    registered = require_consent(plan.data_root, plan.consent_id, uses, started.date())
    with opened(source, settings) as info:
        frame_bytes = info.width * info.height * (3 if info.pixel_format == "BGR8" else 1)
        check_free_space(
            plan.data_root,
            required_bytes(frame_bytes, info.frame_rate, plan.max_duration_s) + RESERVE_BYTES,
        )
        directory = session_layout.create_session(plan.data_root, plan.session_id, info.camera_id)
        manifest_path = session_layout.manifest_path(directory)
        manifest = SessionManifest(
            session_id=plan.session_id,
            created_utc=started.isoformat(timespec="seconds"),
            status="recording",
            consent=registered.consent,
            retention_until=registered.retention_until,
            movement=plan.movement,
            software=SoftwareRecord.current(),
            cameras=(
                replace(
                    CameraRecord.from_info(info),
                    distance_m=plan.camera_distance_m,
                    height_m=plan.camera_height_m,
                    settings_profile=plan.settings_profile,
                ),
            ),
        )
        manifest.save(manifest_path)
        logs = session_layout.logs_dir(directory)
        with (
            session_log(logs / "app.jsonl"),
            HealthLog(logs / "health.jsonl", HealthSampler(plan.data_root)),
            Recorder(
                session_layout.raw_dir(directory, info.camera_id),
                plan.session_id,
                info.camera_id,
                frame_bytes,
                buffer_bytes=buffer_bytes,
            ) as recorder,
        ):
            reason, failed = _capture(source, recorder, plan, on_frame, stop, clock)
            result = recorder.close()
            manifest = _finish(manifest, info, source, result, reason, failed)
            manifest.save(manifest_path)
            logger.info(
                "session_id=%s %s after %d frames: %s",
                plan.session_id,
                manifest.status,
                result.frames,
                manifest.stop_reason,
            )
    return RecordedSession(directory, manifest, result)


def _capture(
    source: CameraSource,
    recorder: Recorder,
    plan: SessionPlan,
    on_frame: Callable[[FramePacket], None] | None,
    stop: threading.Event | None,
    clock: Clock,
) -> tuple[str, bool]:
    """Move frames from the source to the recorder; return why it ended and if that is a failure."""
    end_ns = clock() + round(plan.max_duration_s * 1e9)
    next_disk_check_ns = 0
    while True:
        now_ns = clock()
        if stop is not None and stop.is_set():
            return "stopped", False
        if now_ns >= end_ns:
            return "duration", False
        if now_ns >= next_disk_check_ns:
            next_disk_check_ns = now_ns + 1_000_000_000
            if disk_usage(plan.data_root).free < RESERVE_BYTES:
                return "disk_full: less than 1 GB is free", True
        try:
            packet = source.read(timeout_s=0.5)
            if packet is None:
                continue
            recorder.write(packet)
        except EndOfStream:
            return "end_of_stream", False
        except CaptureError as error:
            return f"capture_error: {error}", True
        except RecordingOverrunError as error:
            return f"recording_overrun: {error}", True
        except RecorderError as error:
            return f"recorder_error: {error}", True
        if on_frame is not None:
            on_frame(packet)


def _finish(
    manifest: SessionManifest,
    info: CameraInfo,
    source: CameraSource,
    result: RecorderResult,
    reason: str,
    failed: bool,
) -> SessionManifest:
    if result.error is not None and not failed:
        reason, failed = f"recorder_error: {result.error}", True
    raw = f"raw/{info.camera_id}"
    return replace(
        manifest,
        status="failed" if failed else "complete",
        stop_reason=reason,
        cameras=(manifest.cameras[0].with_stats(source.stats()),),
        files=tuple(
            FileRecord(f"{raw}/{name}", digest) for name, digest in result.checksums.items()
        ),
    )
