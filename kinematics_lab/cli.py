"""Command-line entry point: `kinlab`."""

import argparse
import itertools
import logging
from collections.abc import Sequence
from pathlib import Path

import cv2

from kinematics_lab import __version__
from kinematics_lab.capture.base import CameraSettings, iter_frames, opened
from kinematics_lab.capture.file_source import VideoFileSource
from kinematics_lab.pose.loader import create_estimator
from kinematics_lab.viewer.overlay import draw_pose_frame


def build_parser() -> argparse.ArgumentParser:
    """Build the `kinlab` argument parser."""
    parser = argparse.ArgumentParser(prog="kinlab", description=__doc__)
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true", help="log debug messages")
    commands = parser.add_subparsers(dest="command", required=True)

    replay = commands.add_parser("replay", help="read a video file through the capture path")
    replay.add_argument("video", type=Path, help="video file to replay")
    replay.add_argument("--camera-id", default="file-01", help="camera name for the frames")
    replay.add_argument("--session-id", default="replay", help="session name for the frames")
    replay.add_argument(
        "--realtime", action="store_true", help="deliver frames at their original pace"
    )
    replay.set_defaults(handler=run_replay)

    overlay = commands.add_parser("overlay", help="draw estimated skeletons on a video file")
    overlay.add_argument("video", type=Path, help="video file to read")
    overlay.add_argument("--out", type=Path, required=True, help="MP4 file to write")
    add_model_arguments(overlay)
    overlay.add_argument("--max-frames", type=int, help="stop after this many frames")
    overlay.set_defaults(handler=run_overlay)
    return parser


def add_model_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the options that choose and locate a pose model."""
    parser.add_argument("--model", required=True, help="registry key, e.g. yolo11n-pose-8.4.0")
    parser.add_argument("--detector", help="person detector registry key, for RTMPose models")
    parser.add_argument(
        "--weights-dir", type=Path, required=True, help="directory with downloaded model weights"
    )
    parser.add_argument(
        "--manifests-dir", type=Path, default=Path("models"), help="directory with manifests"
    )
    parser.add_argument("--device", default="cpu", help="inference device, e.g. cpu or cuda")
    parser.add_argument(
        "--min-score", type=float, default=0.3, help="minimum keypoint confidence to use"
    )


def run_replay(args: argparse.Namespace) -> int:
    """Replay a video file and print a frame summary."""
    source = VideoFileSource(
        args.video, camera_id=args.camera_id, session_id=args.session_id, realtime=args.realtime
    )
    first = last = None
    with opened(source, CameraSettings()) as info:
        for packet in iter_frames(source):
            if first is None:
                first = packet
            last = packet
        stats = source.stats()
    print(f"{args.video.name}: {info.width}x{info.height} at {info.frame_rate:.3f} fps")
    print(f"frames: {stats.frames}, dropped: {stats.dropped_frames}")
    if first is not None and last is not None:
        duration_s = (last.timestamp_ns - first.timestamp_ns) / 1e9
        print(f"frame_id {first.frame_id}..{last.frame_id}, duration {duration_s:.3f} s")
    return 0


def run_overlay(args: argparse.Namespace) -> int:
    """Estimate poses on every frame of a video and write an annotated copy."""
    estimator = create_estimator(
        args.model,
        manifests_dir=args.manifests_dir,
        weights_dir=args.weights_dir,
        detector_key=args.detector,
        device=args.device,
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


def main(argv: Sequence[str] | None = None) -> int:
    """Run the `kinlab` command and return its exit status."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    status: int = args.handler(args)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
