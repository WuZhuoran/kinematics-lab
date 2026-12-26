"""Command-line entry point: `kinlab`."""

import argparse
import dataclasses
import itertools
import json
import logging
import os
import signal
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

from kinematics_lab import __version__
from kinematics_lab.analysis.comparison import (
    RepetitionSummary,
    mean_and_sd,
    summarise,
    time_normalised_curves,
)
from kinematics_lab.analysis.framing import DEFAULT_MARGIN, check_framing
from kinematics_lab.analysis.hints import improvement_hints
from kinematics_lab.analysis.live import LiveAnalysis
from kinematics_lab.analysis.offline import AnalyzedFrame, OfflineRunStats, analyze_offline
from kinematics_lab.analysis.repetitions import KEY_FRAME_NAMES, Repetition
from kinematics_lab.capture.base import (
    CameraSettings,
    CameraSource,
    CaptureError,
    host_monotonic_ns,
    iter_frames,
    opened,
)
from kinematics_lab.capture.file_source import Pacer, VideoFileSource
from kinematics_lab.capture.nicla_source import (
    SUPPORTED_SIZES,
    WIFI_PORT,
    NetworkAddress,
    NiclaSource,
)
from kinematics_lab.capture.session_source import RecordedSessionSource, find_camera
from kinematics_lab.geometry.angles import ANGLE_NAMES, CONVENTION_VERSION
from kinematics_lab.geometry.calibration import (
    BoardDetector,
    CalibrationError,
    CharucoBoard,
    calibrate,
    spread,
)
from kinematics_lab.monitoring.performance import PerformanceReport
from kinematics_lab.pose.loader import create_estimator
from kinematics_lab.pose.registry import load_registry
from kinematics_lab.recording.disk_space import DiskSpaceError
from kinematics_lab.recording.manifest import (
    Movement,
    RunRecord,
    SessionManifest,
    add_run,
    new_session_id,
)
from kinematics_lab.recording.report import measure_performance, save_performance
from kinematics_lab.recording.session import SessionPlan, record_session
from kinematics_lab.recording.transcode import transcode
from kinematics_lab.storage import session_layout
from kinematics_lab.storage.consent import ConsentError
from kinematics_lab.storage.pose_store import export_csv, read_pose2d, write_angles, write_pose2d
from kinematics_lab.storage.repetition_store import (
    VIEWS,
    RepetitionSet,
    correct_repetition,
    load_track,
    read_repetitions,
    segment_files,
    write_repetitions,
)
from kinematics_lab.storage.retention import audit_log_path, check_retention, delete_session
from kinematics_lab.storage.score_store import compare_with_reference, write_comparison
from kinematics_lab.tracking.subject_selector import SubjectSelector
from kinematics_lab.viewer.curves import draw_curves
from kinematics_lab.viewer.differences import (
    DifferenceView,
    ShownRepetition,
    play_differences,
    render_differences,
)
from kinematics_lab.viewer.frames import Frames, SessionFrames, VideoFrames
from kinematics_lab.viewer.overlay import draw_pose_frame
from kinematics_lab.viewer.player import SessionData, identity, play, render_video


def build_parser() -> argparse.ArgumentParser:
    """Build the `kinlab` argument parser."""
    parser = argparse.ArgumentParser(prog="kinlab", description=__doc__)
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true", help="log debug messages")
    commands = parser.add_subparsers(dest="command", required=True)

    replay = commands.add_parser(
        "replay", help="read a video file or a recorded session through the capture path"
    )
    add_replay_arguments(replay)
    replay.add_argument(
        "--realtime", action="store_true", help="deliver frames at their original pace"
    )
    replay.set_defaults(handler=run_replay)

    nicla = commands.add_parser(
        "nicla", help="stream from a Nicla Vision and report frame rate and drops"
    )
    add_nicla_arguments(nicla)
    nicla.add_argument("--camera-id", default="nicla-01", help="camera name for the frames")
    nicla.add_argument("--session-id", default="nicla-check", help="session name for the frames")
    nicla.add_argument(
        "--seconds", type=float, default=10.0, help="how long to stream; Ctrl+C stops early"
    )
    nicla.add_argument("--snapshot", type=Path, help="save the last frame to this image file")
    nicla.set_defaults(handler=run_nicla)

    record = commands.add_parser(
        "record", help="record a session with its frame identities and manifest"
    )
    record.add_argument(
        "--camera", choices=["nicla", "file"], default="nicla", help="where frames come from"
    )
    record.add_argument("--video", type=Path, help="video to record from with --camera file")
    record.add_argument("--camera-id", help="camera name; defaults to nicla-01 or file-01")
    add_nicla_arguments(record)
    record.add_argument(
        "--data-root", type=Path, required=True, help="directory with consent/ and sessions/"
    )
    record.add_argument(
        "--consent-id", required=True, help="ID in consent/consent_register.csv, e.g. C-0007"
    )
    record.add_argument("--discipline", default="taekwondo", help="e.g. taekwondo or dance")
    record.add_argument("--label", required=True, help="movement, e.g. front_kick")
    record.add_argument("--planned-reps", type=int, help="repetitions the subject will perform")
    record.add_argument(
        "--seconds", type=float, default=600.0, help="longest recording; Ctrl+C stops early"
    )
    record.add_argument(
        "--camera-distance-m", type=float, help="measured distance from camera to subject"
    )
    record.add_argument(
        "--camera-height-m", type=float, help="measured height of the lens above the floor"
    )
    live = record.add_argument_group("live analysis", "estimate poses while recording")
    add_model_arguments(live, required=False)
    live.add_argument("--csv", action="store_true", help="also export the live tables as CSV")
    live.add_argument(
        "--slow-inference-ms",
        type=float,
        default=0.0,
        help="wait this long before each live inference, to test falling behind",
    )
    live.add_argument(
        "--slow-after", type=float, default=0.0, help="seconds before --slow-inference-ms applies"
    )
    record.set_defaults(handler=run_record)

    overlay = commands.add_parser("overlay", help="draw estimated skeletons on a video file")
    overlay.add_argument("video", type=Path, help="video file to read")
    overlay.add_argument("--out", type=Path, required=True, help="MP4 file to write")
    add_model_arguments(overlay)
    overlay.add_argument("--max-frames", type=int, help="stop after this many frames")
    overlay.set_defaults(handler=run_overlay)

    analyze = commands.add_parser(
        "analyze", help="estimate poses and angles on every frame of a video or session"
    )
    add_replay_arguments(analyze)
    add_model_arguments(analyze)
    analyze.add_argument(
        "--data-root",
        type=Path,
        help="write poses, angles and a run summary under this directory; "
        "results of a recorded session always go into the session",
    )
    analyze.add_argument("--csv", action="store_true", help="also export the tables as CSV")
    analyze.set_defaults(handler=run_analyze)

    segment = commands.add_parser(
        "segment", help="find the front kicks in an analysed video or session"
    )
    segment.add_argument(
        "session", type=Path, nargs="?", help="session directory; uses its latest offline run"
    )
    segment.add_argument("--camera-id", help="camera of the session, if it has several")
    segment.add_argument("--poses", type=Path, help="pose2d Parquet file, instead of a session")
    segment.add_argument("--angles", type=Path, help="angles Parquet file, instead of a session")
    segment.add_argument(
        "--view",
        required=True,
        choices=VIEWS,
        help="where the camera stood; kicks are only measured reliably from the side",
    )
    segment.set_defaults(handler=run_segment)

    correct = commands.add_parser("correct", help="correct the key frames of one repetition")
    correct.add_argument("repetitions", type=Path, help="repetitions JSON file")
    correct.add_argument("--rep", type=int, required=True, help="repetition number, from 1")
    for key_frame in KEY_FRAME_NAMES:
        correct.add_argument(f"--{key_frame}", type=int, help=f"frame ID of the {key_frame}")
    correct.set_defaults(handler=run_correct)

    compare = commands.add_parser("compare", help="compare the front kicks of two sessions")
    compare.add_argument("first", type=Path, help="repetitions JSON file of the first session")
    compare.add_argument("second", type=Path, help="repetitions JSON file of the second session")
    compare.add_argument("--out", type=Path, required=True, help="image file for the angle curves")
    compare.set_defaults(handler=run_compare)

    score = commands.add_parser(
        "score", help="score front kicks against a reference video (experimental)"
    )
    score.add_argument("reference", type=Path, help="repetitions JSON file of the reference")
    score.add_argument("attempt", type=Path, help="repetitions JSON file of the attempt")
    score.add_argument(
        "--reference-rep", type=int, default=1, help="reference repetition to compare with"
    )
    score.add_argument(
        "--mirror", action="store_true", help="compare left kicks with a right one, or vice versa"
    )
    score.set_defaults(handler=run_score)

    differences = commands.add_parser(
        "differences", help="show a kick next to the reference and what to change (experimental)"
    )
    differences.add_argument("reference", type=Path, help="repetitions JSON file of the reference")
    differences.add_argument("attempt", type=Path, help="repetitions JSON file of the attempt")
    differences.add_argument("--rep", type=int, default=1, help="attempt repetition to show")
    differences.add_argument(
        "--reference-rep", type=int, default=1, help="reference repetition to compare with"
    )
    differences.add_argument(
        "--mirror", action="store_true", help="compare left kicks with a right one, or vice versa"
    )
    for name in ("reference", "attempt"):
        differences.add_argument(
            f"--{name}-video", type=Path, help=f"video of the {name}, unless it was recorded here"
        )
    differences.add_argument(
        "--ghost", action="store_true", help="draw the reference skeleton over the attempt"
    )
    differences.add_argument("--out", type=Path, help="write an MP4 file instead of a window")
    differences.add_argument(
        "--min-score", type=float, default=0.3, help="minimum keypoint confidence to draw"
    )
    differences.set_defaults(handler=run_differences)

    for name, help_text, handler in (
        ("view", "step through a video or session with stored skeletons and angles", run_view),
        ("render", "write a video with stored skeletons and an angle panel", run_render),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument(
            "input", type=Path, help="the video that was analysed, or a session directory"
        )
        command.add_argument(
            "--poses", type=Path, help="pose2d Parquet file; for a session, its latest offline run"
        )
        command.add_argument("--angles", type=Path, help="angles Parquet file, as for --poses")
        command.add_argument("--camera-id", help="camera of the session, if it has several")
        command.add_argument("--repetitions", type=Path, help="repetitions JSON file")
        command.add_argument(
            "--min-score", type=float, default=0.3, help="minimum keypoint confidence to draw"
        )
        if name == "render":
            command.add_argument("--out", type=Path, required=True, help="MP4 file to write")
        command.set_defaults(handler=handler)

    framing = commands.add_parser(
        "framing", help="check that the whole body stayed in the picture of an analysed session"
    )
    framing.add_argument("session", type=Path, help="session directory")
    framing.add_argument("--camera-id", help="camera of the session, if it has several")
    framing.add_argument(
        "--margin",
        type=float,
        default=DEFAULT_MARGIN,
        help="border to keep free, as a share of the shorter image side",
    )
    framing.add_argument(
        "--min-score", type=float, default=0.3, help="minimum keypoint confidence to use"
    )
    framing.set_defaults(handler=run_framing)

    board = commands.add_parser("board", help="draw a ChArUco board to print for calibration")
    add_board_arguments(board)
    board.add_argument("--dpi", type=int, default=300, help="resolution of the printer")
    board.add_argument("--out", type=Path, required=True, help="PNG file to write")
    board.set_defaults(handler=run_board)

    calibration = commands.add_parser(
        "calibrate", help="measure a camera's focal length and distortion with a ChArUco board"
    )
    calibration.add_argument(
        "inputs",
        type=Path,
        nargs="+",
        help="sessions or videos of the board; with several, each is calibrated on its own "
        "and the spread is reported",
    )
    add_board_arguments(calibration)
    calibration.add_argument("--camera-id", help="camera name; needed for videos")
    calibration.add_argument(
        "--data-root", type=Path, required=True, help="directory to write calibrations/ in"
    )
    calibration.add_argument(
        "--every", type=positive_int, default=5, help="look at every n-th frame"
    )
    calibration.set_defaults(handler=run_calibrate)

    retention = commands.add_parser(
        "retention", help="list sessions past their retention date, and delete them"
    )
    retention.add_argument("--data-root", type=Path, required=True, help="directory with sessions/")
    retention.add_argument(
        "--delete", action="store_true", help="delete the listed sessions; this can't be undone"
    )
    retention.set_defaults(handler=run_retention)
    return parser


def add_board_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the options that describe a printed ChArUco board."""
    board = CharucoBoard()
    parser.add_argument("--columns", type=int, default=board.columns, help="squares per row")
    parser.add_argument("--rows", type=int, default=board.rows, help="squares per column")
    parser.add_argument(
        "--square-mm", type=float, default=board.square_mm, help="side of a square on the print"
    )
    parser.add_argument(
        "--marker-mm", type=float, default=board.marker_mm, help="side of a marker on the print"
    )


def positive_int(text: str) -> int:
    """Parse a command-line whole number above zero."""
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text} is not a positive number")
    return value


def add_replay_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the options that choose a video file or a recorded session."""
    parser.add_argument(
        "input", type=Path, help="video file, or directory of a session made by `kinlab record`"
    )
    parser.add_argument(
        "--camera-id",
        help="camera name for a video's frames (default: file-01), or camera of a session to read",
    )
    parser.add_argument(
        "--session-id", help="session name for a video's frames; defaults to the file name"
    )


def add_nicla_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the options of the Nicla Vision."""
    parser.add_argument(
        "--port",
        type=Path,
        default=default_nicla_port(),
        help="serial port of the Nicla (default: $KINLAB_NICLA_PORT, else the first "
        "/dev/serial/by-id/usb-Arduino_Nicla_Vision* link, else /dev/ttyACM0)",
    )
    parser.add_argument(
        "--wifi",
        type=NetworkAddress.parse,
        metavar="HOST[:PORT]",
        help="connect to the Nicla over Wi-Fi instead of USB, e.g. 192.168.1.50 "
        f"(default port {WIFI_PORT}); `kinlab nicla` over USB prints the address",
    )
    parser.add_argument(
        "--size", choices=[f"{w}x{h}" for w, h in SUPPORTED_SIZES], default="640x480"
    )
    parser.add_argument("--quality", type=int, default=50, help="JPEG quality on the Nicla, 1-100")


def default_nicla_port() -> Path:
    """The Nicla's serial port: `KINLAB_NICLA_PORT`, its by-id link, or `/dev/ttyACM0`.

    The `ttyACM` number can change when the board resets, so the by-id link is
    preferred. Inside the Docker image that link doesn't exist, and
    `scripts/jetson/kinlab-docker.sh` sets `KINLAB_NICLA_PORT` instead.
    """
    if configured := os.environ.get("KINLAB_NICLA_PORT"):
        return Path(configured)
    links = sorted(Path("/dev/serial/by-id").glob("usb-Arduino_Nicla_Vision*"))
    return links[0] if links else Path("/dev/ttyACM0")


def add_model_arguments(
    parser: argparse.ArgumentParser | argparse._ArgumentGroup, *, required: bool = True
) -> None:
    """Add the options that choose and locate a pose model."""
    parser.add_argument("--model", required=required, help="registry key, e.g. yolo11n-pose-8.4.0")
    parser.add_argument("--detector", help="person detector registry key, for RTMPose models")
    parser.add_argument(
        "--weights-dir",
        type=Path,
        required=required,
        help="directory with downloaded model weights",
    )
    parser.add_argument(
        "--manifests-dir", type=Path, default=Path("models"), help="directory with manifests"
    )
    parser.add_argument("--device", default="cpu", help="inference device, e.g. cpu or cuda")
    parser.add_argument(
        "--tensorrt",
        action="store_true",
        help="build (once) and run TensorRT engines on the GPU; needs --device cuda:0",
    )
    parser.add_argument(
        "--min-score", type=float, default=0.3, help="minimum keypoint confidence to use"
    )


def replay_source(
    args: argparse.Namespace, *, realtime: bool = False
) -> VideoFileSource | RecordedSessionSource:
    """Open the video file or recorded session named on the command line."""
    if args.input.is_dir():
        if args.session_id is not None:
            raise SystemExit("--session-id applies to video files; a session keeps its own name")
        pacer = Pacer() if realtime else None
        return RecordedSessionSource(args.input, camera_id=args.camera_id, pacer=pacer)
    return VideoFileSource(
        args.input,
        camera_id=args.camera_id or "file-01",
        session_id=args.session_id or args.input.stem,
        realtime=realtime,
    )


def run_replay(args: argparse.Namespace) -> int:
    """Replay a video file or a session and print a frame summary."""
    source = replay_source(args, realtime=args.realtime)
    first = last = None
    with opened(source, CameraSettings()) as info:
        for packet in iter_frames(source):
            if first is None:
                first = packet
            last = packet
        stats = source.stats()
    print(f"{args.input.name}: {info.width}x{info.height} at {info.frame_rate:.3f} fps")
    print(f"frames: {stats.frames}, dropped: {stats.dropped_frames}")
    if first is not None and last is not None:
        duration_s = (last.timestamp_ns - first.timestamp_ns) / 1e9
        print(f"frame_id {first.frame_id}..{last.frame_id}, duration {duration_s:.3f} s")
    return 0


def describe_nicla_wifi(status: dict[str, Any] | None) -> str:
    """Explain the Wi-Fi state that the Nicla reports."""
    if status is None:
        return "not set up"
    if status["connected"]:
        return f"connected, use --wifi {status['address']}:{status['port']}"
    return f"not connected ({status.get('error', 'still joining, or wrong network or password')})"


def run_nicla(args: argparse.Namespace) -> int:
    """Stream from a Nicla Vision and print its frame rate, intervals and drops."""
    width, height = (int(value) for value in args.size.split("x"))
    port = args.wifi or args.port
    source = NiclaSource(
        port, camera_id=args.camera_id, session_id=args.session_id, jpeg_quality=args.quality
    )
    timestamps: list[int] = []
    last = None
    with opened(source, CameraSettings(width=width, height=height)) as info:
        print(
            f"{info.model} on {port}: {info.width}x{info.height}, "
            f"OpenMV {info.applied_settings['firmware']}, "
            f"{info.frame_rate:.1f} fps on the board"
        )
        print(f"Wi-Fi: {describe_nicla_wifi(info.applied_settings.get('wifi'))}")
        end_ns = host_monotonic_ns() + round(args.seconds * 1e9)
        try:
            while host_monotonic_ns() < end_ns:
                packet = source.read(timeout_s=1.0)
                if packet is not None:
                    timestamps.append(packet.timestamp_ns)
                    last = packet
        except KeyboardInterrupt:
            print("stopped")
        stats = source.stats()
    if len(timestamps) >= 2:
        intervals_ms = np.diff(timestamps) / 1e6
        duration_s = (timestamps[-1] - timestamps[0]) / 1e9
        p50, p95 = np.percentile(intervals_ms, [50, 95])
        fps = (stats.frames - 1) / duration_s
        print(f"frames: {stats.frames} in {duration_s:.1f} s, {fps:.1f} fps")
        print(
            f"frame interval: p50 {p50:.1f} ms, p95 {p95:.1f} ms, max {intervals_ms.max():.1f} ms"
        )
    else:
        print(f"frames: {stats.frames}")
    print(
        f"dropped: {stats.dropped_frames}, undecodable: {stats.incomplete_frames}, "
        f"reconnects: {stats.reconnects}"
    )
    if args.snapshot is not None and last is not None:
        args.snapshot.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(args.snapshot), last.image):
            raise CaptureError(f"could not write {args.snapshot}")
        print(f"wrote frame {last.frame_id} to {args.snapshot}")
    return 0


def run_record(args: argparse.Namespace) -> int:
    """Record a session, make its MP4 and print what was stored."""
    movement = Movement(args.discipline, args.label, args.planned_reps)
    session_id = new_session_id(movement, datetime.now(UTC))
    plan = SessionPlan(
        args.data_root,
        session_id,
        args.consent_id,
        movement,
        args.seconds,
        camera_distance_m=args.camera_distance_m,
        camera_height_m=args.camera_height_m,
    )
    source, settings = create_source(args, session_id)
    live = create_live_analysis(args) if args.model is not None else None
    stop = threading.Event()
    for signal_number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signal_number, lambda *_: stop.set())
    try:
        if live is None:
            session = record_session(source, settings, plan, stop=stop)
        else:
            uses = frozenset({"recording", "analysis"})
            with live:
                session = record_session(
                    source, settings, plan, uses=uses, on_frame=live.submit, stop=stop
                )
    except (ConsentError, DiskSpaceError, CaptureError) as error:
        print(f"not recorded: {error}")
        return 1
    camera, stored = session.manifest.cameras[0], session.recorder
    print(f"{session.manifest.status} ({session.manifest.stop_reason}): {session.directory}")
    print(
        f"frames: {camera.frames} received, {stored.frames} stored, {camera.dropped_frames} "
        f"dropped by the camera, {camera.reconnects} reconnects"
    )
    print(
        f"recording buffer: at most {stored.max_depth} of {stored.buffer_frames} frames, "
        f"{stored.overrun_alarms} overrun alarms"
    )
    report = measure_performance(session, live)
    save_performance(report, session_layout.logs_dir(session.directory) / "performance.json")
    print_performance(report)
    if live is not None and live.frames:
        for path in write_outputs(
            args,
            live.frames,
            live.stats,
            mode="live",
            source_name=camera.camera_id,
            manifest_path=session_layout.manifest_path(session.directory),
        ):
            print(f"wrote {path}")
    if stored.frames >= 2:
        raw = session_layout.raw_dir(session.directory, camera.camera_id)
        video = session_layout.video_path(args.data_root, session_id, camera.camera_id)
        print(f"wrote {transcode(raw, video)} frames to {video}")
    return 0 if session.manifest.status == "complete" else 1


def create_live_analysis(args: argparse.Namespace) -> LiveAnalysis:
    """Load and warm up the model that `kinlab record` was asked to run."""
    if args.weights_dir is None:
        raise SystemExit("kinlab record: --model needs --weights-dir")
    estimator = create_estimator(
        args.model,
        manifests_dir=args.manifests_dir,
        weights_dir=args.weights_dir,
        detector_key=args.detector,
        device=args.device,
        tensorrt=args.tensorrt,
    )
    estimator.warmup()

    def extra_delay_s(elapsed_s: float) -> float:
        return args.slow_inference_ms / 1000 if elapsed_s >= args.slow_after else 0.0

    return LiveAnalysis(estimator, min_score=args.min_score, extra_delay_s=extra_delay_s)


def print_performance(report: PerformanceReport) -> None:
    """Print frame rates and latency, capture and inference apart."""
    if report.frame_interval_ms is not None:
        interval = report.frame_interval_ms
        print(
            f"capture: {report.capture_fps} fps, frame interval p50 {interval.p50} ms, "
            f"p95 {interval.p95} ms, max {interval.max} ms"
        )
    if report.frames_inferred is not None:
        print(
            f"live inference: {report.inference_fps} fps, {report.frames_inferred} frames, "
            f"{report.frames_discarded} skipped, {report.pose_failed} failed"
        )
    if report.latency_ms is not None:
        latency = report.latency_ms
        print(f"latency: p50 {latency.p50} ms, p95 {latency.p95} ms, p99 {latency.p99} ms")


def create_source(args: argparse.Namespace, session_id: str) -> tuple[CameraSource, CameraSettings]:
    """Build the source that `kinlab record` was asked to use, and its settings."""
    if args.camera == "file":
        if args.video is None:
            raise SystemExit("kinlab record: --camera file needs --video")
        file_source = VideoFileSource(
            args.video, camera_id=args.camera_id or "file-01", session_id=session_id, realtime=True
        )
        return file_source, CameraSettings()
    width, height = (int(value) for value in args.size.split("x"))
    nicla = NiclaSource(
        args.wifi or args.port,
        camera_id=args.camera_id or "nicla-01",
        session_id=session_id,
        jpeg_quality=args.quality,
    )
    return nicla, CameraSettings(width=width, height=height)


def run_overlay(args: argparse.Namespace) -> int:
    """Estimate poses on every frame of a video and write an annotated copy."""
    estimator = create_estimator(
        args.model,
        manifests_dir=args.manifests_dir,
        weights_dir=args.weights_dir,
        detector_key=args.detector,
        device=args.device,
        tensorrt=args.tensorrt,
    )
    estimator.warmup(3)
    source = VideoFileSource(args.video, camera_id="file-01", session_id="overlay")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    total_ms = 0.0
    count = 0
    with opened(source, CameraSettings()) as info:
        writer = cv2.VideoWriter(
            str(args.out),
            cv2.VideoWriter.fourcc(*"mp4v"),
            info.frame_rate,
            (info.width, info.height),
        )
        try:
            for frame in itertools.islice(iter_frames(source), args.max_frames):
                pose = estimator.infer(frame)
                writer.write(draw_pose_frame(frame.image, pose, args.min_score))
                total_ms += pose.inference_ms
                count += 1
        finally:
            writer.release()
    print(f"wrote {count} frames to {args.out} with {estimator.model_id}")
    print(f"mean inference {total_ms / max(count, 1):.1f} ms per frame")
    return 0


def run_analyze(args: argparse.Namespace) -> int:
    """Run offline analysis on a video or session and print a summary of the angles."""
    source = replay_source(args)
    if isinstance(source, RecordedSessionSource):
        if "analysis" not in source.manifest.consent.uses:
            print(f"not analysed: consent {source.manifest.consent.consent_id} does not cover it")
            return 1
        # <data root>/sessions/<session>
        args.data_root = args.input.resolve().parents[1]
    estimator = create_estimator(
        args.model,
        manifests_dir=args.manifests_dir,
        weights_dir=args.weights_dir,
        detector_key=args.detector,
        device=args.device,
        tensorrt=args.tensorrt,
    )
    estimator.warmup(3)
    stats = OfflineRunStats()
    with opened(source, CameraSettings()) as info:
        selector = SubjectSelector((info.width, info.height))
        frames = list(analyze_offline(source, estimator, selector, stats, min_score=args.min_score))
    valid: dict[str, list[float]] = {name: [] for name in ANGLE_NAMES}
    for frame in frames:
        for angle in frame.angles:
            if angle.value_deg is not None:
                valid[angle.name].append(angle.value_deg)
    print(f"{args.input.name}: {stats.frames} frames with {estimator.model_id}")
    print(
        f"pose_failed {stats.pose_failed}, no subject {stats.no_subject}, "
        f"throughput {stats.throughput_fps:.1f} fps, "
        f"mean inference {stats.inference_ms_total / max(stats.frames, 1):.1f} ms"
    )
    print("angle            valid   min (deg)  max (deg)   [2D image plane]")
    for name, values in valid.items():
        share = 100 * len(values) / max(stats.frames, 1)
        low, high = (min(values), max(values)) if values else (float("nan"), float("nan"))
        print(f"{name:<16} {share:5.1f}%  {low:9.1f}  {high:9.1f}")
    if args.data_root is not None:
        recorded = isinstance(source, RecordedSessionSource)
        written = write_outputs(
            args,
            frames,
            stats,
            mode="offline",
            source_name=args.input.name,
            manifest_path=session_layout.manifest_path(args.input) if recorded else None,
        )
        for path in written:
            print(f"wrote {path}")
    return 0


def write_outputs(
    args: argparse.Namespace,
    frames: list[AnalyzedFrame],
    stats: OfflineRunStats,
    *,
    mode: Literal["offline", "live"],
    source_name: str,
    manifest_path: Path | None,
) -> list[Path]:
    """Write a run's poses, angles and summary, and list the run in the session manifest.

    Live results get their own files, because they lack the skipped frames.
    """
    model_id = next((f.pose.model_id for f in frames if f.pose is not None), None)
    if model_id is None:
        raise SystemExit(f"{source_name}: no frame was analysed, so there is nothing to write")
    session_id, camera_id = frames[0].session_id, frames[0].camera_id
    root: Path = args.data_root
    name = model_id if mode == "offline" else f"{model_id}__live"
    pose_path = session_layout.pose2d_path(root, session_id, camera_id, name)
    angles_path = session_layout.angles_path(root, session_id, camera_id, name)
    write_pose2d(pose_path, frames)
    write_angles(angles_path, frames)
    written = [pose_path, angles_path]
    if args.csv:
        for parquet in (pose_path, angles_path):
            export_csv(parquet, parquet.with_suffix(".csv"))
            written.append(parquet.with_suffix(".csv"))
    created = datetime.now(UTC)
    run_id = f"{created:%Y%m%dT%H%M%SZ}"
    manifest = load_registry(args.manifests_dir)[args.model]
    summary = {
        "schema_version": "0.1",
        "run_id": run_id,
        "created_utc": created.isoformat(timespec="seconds"),
        "mode": mode,
        "session_id": session_id,
        "camera_id": camera_id,
        "source_file": source_name,
        "model": {
            "model_id": model_id,
            "manifest": args.model,
            "sha256": manifest.sha256,
            "license": manifest.license,
            "detector": args.detector,
        },
        "angles": {"convention_version": CONVENTION_VERSION, "space": "image_plane"},
        "min_score": args.min_score,
        "stats": {
            "frames": stats.frames,
            "pose_failed": stats.pose_failed,
            "no_subject": stats.no_subject,
            "throughput_fps": round(stats.throughput_fps, 2),
            "mean_inference_ms": round(stats.inference_ms_total / max(stats.frames, 1), 2),
        },
        "files": [path.relative_to(root).as_posix() for path in written],
    }
    results = session_layout.results_path(root, session_id, run_id)
    results.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    written.append(results)
    if manifest_path is not None:
        add_run(manifest_path, RunRecord(run_id, model_id, args.model, mode))
    return written


def run_segment(args: argparse.Namespace) -> int:
    """Find front kicks and write them next to the angles file."""
    if args.session is not None:
        manifest = SessionManifest.load(session_layout.manifest_path(args.session))
        camera_id = find_camera(manifest, args.camera_id).camera_id
        poses, angles = latest_results(args.session, manifest, camera_id)
    elif args.poses is not None and args.angles is not None:
        poses, angles = args.poses, args.angles
    else:
        raise SystemExit("give a session directory, or both --poses and --angles")
    data = segment_files(poses, angles, args.view)
    path = angles.with_name(f"repetitions__{data.model_id}.json")
    write_repetitions(path, data)
    print(f"{data.session_id}: {len(data.repetitions)} front kicks   [2D image plane]")
    for number, rep in enumerate(data.repetitions, start=1):
        print(describe_repetition(number, rep))
    print(f"wrote {path}")
    return 0


def run_correct(args: argparse.Namespace) -> int:
    """Store corrected key frames for one repetition next to the automatic ones."""
    changes = {
        name: getattr(args, name) for name in KEY_FRAME_NAMES if getattr(args, name) is not None
    }
    rep = correct_repetition(args.repetitions, args.rep, changes)
    print(describe_repetition(args.rep, rep))
    return 0


def run_compare(args: argparse.Namespace) -> int:
    """Print statistics of two sessions and draw their time-normalised curves."""
    labels, summaries, curves = [], [], []
    for path in (args.first, args.second):
        data = read_repetitions(path)
        track = load_track(path, data)
        labels.append(f"{data.session_id} ({len(data.repetitions)} kicks)")
        summaries.append([summarise(track, rep) for rep in data.repetitions])
        curves.append([time_normalised_curves(track, rep) for rep in data.repetitions])
    print(f"first:  {labels[0]}\nsecond: {labels[1]}")
    print("mean ± SD between repetitions, 2D image plane")
    print(f"{'':<16}{'first':>16}{'second':>16}{'difference':>12}")
    for field in dataclasses.fields(RepetitionSummary):
        (mean_1, sd_1), (mean_2, sd_2) = (
            mean_and_sd([getattr(s, field.name) for s in session]) for session in summaries
        )
        print(
            f"{field.name:<16}{f'{mean_1:.2f} ± {sd_1:.2f}':>16}"
            f"{f'{mean_2:.2f} ± {sd_2:.2f}':>16}{mean_2 - mean_1:>+12.2f}"
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    image = draw_curves(list(zip(labels, curves, strict=True)))
    if not cv2.imwrite(str(args.out), image):
        raise OSError(f"could not write {args.out}")
    print(f"wrote {args.out}")
    return 0


def run_score(args: argparse.Namespace) -> int:
    """Score an attempt against a reference, print the metrics and store the result."""
    result = compare_with_reference(
        args.reference, args.attempt, reference_rep=args.reference_rep, mirror=args.mirror
    )
    print(f"reference: {result.reference.session_id}, repetition {result.reference_rep}")
    print(f"attempt:   {result.attempt.session_id}, {len(result.attempt.repetitions)} kicks")
    if result.reason is not None:
        print(f"no score: {result.reason}")
    for rep in result.repetitions:
        metrics = ", ".join(
            f"{name} {'-' if m.score is None else f'{m.score:.0f}%'}"
            for name, m in rep.metrics.items()
        )
        verdict = f"no score ({rep.reason})" if rep.score is None else f"{rep.score:5.1f}%"
        print(f"{rep.repetition} {rep.side}  {verdict}  {metrics}  coverage {rep.coverage:.0%}")
        for hint in improvement_hints(rep, result.profile):
            frames = "-".join(str(frame) for frame in hint.attempt_frames)
            print(f"     {hint.text}  (frame {frames})")
    if result.score is not None:
        print(f"movement accuracy score: {result.score:.1f}%")
    print("experimental, 2D image plane; similarity to this reference, not a grade")
    print(f"wrote {write_comparison(args.attempt, result, datetime.now(UTC))}")
    return 0


def run_differences(args: argparse.Namespace) -> int:
    """Show one attempt repetition next to the reference, in a window or as a video."""
    result = compare_with_reference(
        args.reference, args.attempt, reference_rep=args.reference_rep, mirror=args.mirror
    )
    if result.reason is not None:
        raise SystemExit(f"the sessions can't be compared: {result.reason}")
    if not 1 <= args.rep <= len(result.repetitions):
        raise SystemExit(f"{args.attempt} has {len(result.repetitions)} repetitions")
    score = result.repetitions[args.rep - 1]
    if not score.metrics:
        raise SystemExit(f"repetition {args.rep} can't be compared: {score.reason}")
    with (
        shown_repetition(
            args.reference, result.reference, args.reference_rep, args.reference_video
        ) as reference,
        shown_repetition(args.attempt, result.attempt, args.rep, args.attempt_video) as attempt,
    ):
        view = DifferenceView(
            reference,
            attempt,
            score,
            improvement_hints(score, result.profile),
            result.profile,
            min_score=args.min_score,
            mirrored=args.mirror,
        )
        if args.out is None:
            play_differences(view, ghost=args.ghost)
        else:
            render_differences(view, args.out, ghost=args.ghost)
            print(f"wrote {args.out}")
    return 0


@contextmanager
def shown_repetition(
    path: Path, data: RepetitionSet, number: int, video: Path | None
) -> Iterator[ShownRepetition]:
    """Open the images of a repetition: from `video`, or from the recorded session of `path`."""
    poses = read_pose2d(path.with_name(data.poses_file))
    track, repetition = load_track(path, data), data.repetitions[number - 1]
    if video is not None:
        with VideoFrames(video, data.session_id, data.camera_id) as frames:
            yield ShownRepetition(frames, poses, track, repetition)
        return
    raw = session_layout.raw_dir(path.resolve().parents[2], data.camera_id)
    if not raw.is_dir():
        raise SystemExit(f"{data.session_id} has no recorded frames; give its video file")
    yield ShownRepetition(SessionFrames(raw), poses, track, repetition)


def describe_repetition(number: int, rep: Repetition) -> str:
    """One line with a repetition's key frames and peak angles."""
    frames = rep.key_frames
    return (
        f"{number} {rep.side}  start {frames.start}, chamber {frames.chamber}, "
        f"peak {frames.peak}, end {frames.end}  max hip {rep.max_hip_flexion_deg:.0f}°, "
        f"knee {rep.chamber_knee_flexion_deg:.0f}° at chamber, "
        f"{rep.peak_knee_flexion_deg:.0f}° at peak" + ("  (corrected)" if rep.corrected else "")
    )


def load_session_data(poses: Path, angles: Path, repetitions: Path | None) -> SessionData:
    """Read stored results and, if there is a file for them, the repetitions."""
    data = SessionData.load(poses, angles)
    if repetitions is not None:
        data.repetitions = read_repetitions(repetitions).repetitions
    return data


def run_view(args: argparse.Namespace) -> int:
    """Open the interactive replay viewer."""
    with stored_replay(args) as (frames, data):
        play(frames, data, args.min_score)
    return 0


def run_render(args: argparse.Namespace) -> int:
    """Render the replay view of every frame to a video file."""
    with stored_replay(args) as (frames, data):
        count = render_video(frames, data, args.out, args.min_score)
    print(f"wrote {count} frames to {args.out}")
    return 0


def run_framing(args: argparse.Namespace) -> int:
    """Report keypoints that came too close to the image border, with their frame IDs."""
    manifest = SessionManifest.load(session_layout.manifest_path(args.session))
    camera = find_camera(manifest, args.camera_id)
    poses_path, _ = latest_results(args.session, manifest, camera.camera_id)
    report = check_framing(
        read_pose2d(poses_path),
        (camera.width, camera.height),
        margin=args.margin,
        min_score=args.min_score,
    )
    print(f"camera distance {camera.distance_m} m, height {camera.height_m} m")
    if report.frames == 0:
        print("no subject was found in any frame")
        return 1
    affected = report.affected_frame_ids
    print(f"{len(affected)} of {report.frames} frames have a body part at the image border")
    for problem, by_keypoint in (
        ("near the border", report.near_edge),
        ("possibly cut off", report.cut_off),
    ):
        for name, ids in by_keypoint.items():
            print(f"  {name} {problem}: {len(ids)} frames, first {ids[0]}, last {ids[-1]}")
    if affected:
        print("move the camera back or re-aim it, and record again")
    return 1 if affected else 0


def latest_results(session: Path, manifest: SessionManifest, camera_id: str) -> tuple[Path, Path]:
    """Pose and angle files of a session's latest offline run."""
    offline = [run for run in manifest.runs if run.mode == "offline"]
    if not offline:
        raise SystemExit(f"{session.name} has no offline run; run kinlab analyze first")
    root, model_id = session.resolve().parents[1], offline[-1].model_id
    return (
        session_layout.pose2d_path(root, manifest.session_id, camera_id, model_id),
        session_layout.angles_path(root, manifest.session_id, camera_id, model_id),
    )


@contextmanager
def stored_replay(args: argparse.Namespace) -> Iterator[tuple[Frames, SessionData]]:
    """Open the frames and stored results that `kinlab view` or `render` was asked for."""
    if (args.poses is None) != (args.angles is None):
        raise SystemExit("give both --poses and --angles, or neither")
    if args.input.is_dir():
        manifest = SessionManifest.load(session_layout.manifest_path(args.input))
        camera_id = find_camera(manifest, args.camera_id).camera_id
        poses, angles = args.poses, args.angles
        if poses is None:
            poses, angles = latest_results(args.input, manifest, camera_id)
        raw = session_layout.raw_dir(args.input, camera_id)
        yield SessionFrames(raw), load_session_data(poses, angles, args.repetitions)
        return
    if args.poses is None:
        raise SystemExit("a video needs --poses and --angles")
    data = load_session_data(args.poses, args.angles, args.repetitions)
    with VideoFrames(args.input, *identity(data)) as frames:
        yield frames, data


def run_board(args: argparse.Namespace) -> int:
    """Draw a board as a PNG file and say how large to print it."""
    board = CharucoBoard(args.columns, args.rows, args.square_mm, args.marker_mm)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.out), board.image(args.dpi / 25.4)):
        raise OSError(f"could not write {args.out}")
    width_mm, height_mm = board.columns * board.square_mm, board.rows * board.square_mm
    print(f"wrote {args.out}: print it {width_mm:g} x {height_mm:g} mm large, without scaling")
    print("then measure a square and a marker on the print and pass them to kinlab calibrate")
    return 0


def run_calibrate(args: argparse.Namespace) -> int:
    """Calibrate a camera from each input, store the results and print their spread."""
    board = CharucoBoard(args.columns, args.rows, args.square_mm, args.marker_mm)
    detector = BoardDetector(board)
    created = f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
    results = []
    for number, path in enumerate(args.inputs, start=1):
        source = recorded_or_video(path, args.camera_id)
        views = []
        with opened(source, CameraSettings()) as info:
            for packet in itertools.islice(iter_frames(source), None, None, args.every):
                view = detector.detect(packet.image)
                if view is not None:
                    views.append(view)
        try:
            result = calibrate(
                views,
                board,
                (info.width, info.height),
                calibration_id=f"{info.camera_id}_{created}_{number}",
                camera_id=info.camera_id,
                source=path.name,
            )
        except CalibrationError as error:
            print(f"not calibrated: {error}")
            return 1
        file = session_layout.calibration_path(args.data_root, result.calibration_id)
        result.save(file)
        results.append(result)
        print(
            f"{path.name}: fx {result.fx:.1f}, fy {result.fy:.1f}, cx {result.cx:.1f}, "
            f"cy {result.cy:.1f} px from {result.views} views, "
            f"reprojection error {result.reprojection_rms_px:.2f} px (fit only, not accuracy)"
        )
        print(f"wrote {file}")
    if len({(r.camera_id, r.width, r.height) for r in results}) > 1:
        print("no spread: the inputs are from different cameras or image sizes")
    elif len(results) > 1:
        print(f"spread over {len(results)} calibrations (mean ? SD):")
        for name, (mean, deviation) in spread(results).items():
            print(f"  {name:<3} {mean:10.4g} ? {deviation:.2g}")
    return 0


def recorded_or_video(path: Path, camera_id: str | None) -> CameraSource:
    """Open a session directory or a video file for calibration."""
    if path.is_dir():
        return RecordedSessionSource(path, camera_id=camera_id)
    if camera_id is None:
        raise SystemExit(f"{path.name} is a video; name its camera with --camera-id")
    return VideoFileSource(path, camera_id=camera_id, session_id=path.stem)


def run_retention(args: argparse.Namespace) -> int:
    """List expired sessions and, with `--delete`, delete them."""
    now = datetime.now(UTC)
    report = check_retention(args.data_root, now.date())
    for directory, manifest in report.expired:
        if args.delete:
            delete_session(args.data_root, directory, manifest, now)
        action = "deleted" if args.delete else "expired"
        print(f"{action} {directory.name}: retention date {manifest.retention_until}")
    print(f"{len(report.expired)} expired, {len(report.without_date)} without a retention date")
    for directory in report.without_date:
        print(f"no retention date: {directory.name}")
    if args.delete and report.expired:
        print(f"deletions are recorded in {audit_log_path(args.data_root)}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the `kinlab` command and return its exit status."""
    args = build_parser().parse_args(argv)
    # Session data shows people: files 0640 and directories 0750 at most (SRS-DATA-007).
    os.umask(0o027)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    status: int = args.handler(args)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
