"""Command-line entry point: `kinlab`."""

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

from kinematics_lab import __version__
from kinematics_lab.capture.base import CameraSettings, iter_frames, opened
from kinematics_lab.capture.file_source import VideoFileSource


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
    return parser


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
