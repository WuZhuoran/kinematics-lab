"""Command-line entry point: `kinlab`."""

import argparse
import logging
from collections.abc import Sequence

from kinematics_lab import __version__


def build_parser() -> argparse.ArgumentParser:
    """Build the `kinlab` argument parser."""
    parser = argparse.ArgumentParser(prog="kinlab", description=__doc__)
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true", help="log debug messages")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the `kinlab` command and return its exit status."""
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
