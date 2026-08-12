from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Sequence

from .builder import build_hdf5, discover_arm_dataset, validate_common_args


DEFAULT_HZ = 20.0
DEFAULT_TAG_IDS = (6, 7)


def _nproc() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


EXAMPLES = """examples:
  # Single arm, 20 Hz, --worker-num defaults to nproc
  hommi-dataset PickAndPlace -o pick_and_place.hdf5

  # Single arm, explicit workers
  hommi-dataset PickAndPlace --worker-num 8 -o pick_and_place.hdf5

  # Dual arm. Input order does not matter; output order is left, right.
  hommi-dataset PickAndPlaceLeft PickAndPlaceRight \\
      --type dual-arm --worker-num 16 -o pick_and_place_dual.hdf5
"""


class ArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        self.print_help(sys.stderr)
        self.exit(2, f"\nerror: {message}\n")


def _create_parser() -> argparse.ArgumentParser:
    parser = ArgumentParser(
        description=(
            "Convert HoMMI/FastUMI-style iPhone demonstrations to HDF5. "
            "Main RGB H.264 MP4 files are copied into HDF5 without re-encoding."
        ),
        epilog=EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "input",
        nargs="+",
        type=Path,
        metavar="DIR",
        help="single-arm requires one root; dual-arm requires two roots",
    )
    parser.add_argument("-o", "--output", required=True, type=Path, metavar="FILE.hdf5")
    parser.add_argument(
        "--type",
        choices=("single-arm", "dual-arm"),
        default="single-arm",
        help="dataset type (default: single-arm)",
    )
    parser.add_argument(
        "--hz",
        type=float,
        default=DEFAULT_HZ,
        help="dataset sampling rate (default: 20)",
    )
    parser.add_argument(
        "--worker-num",
        type=int,
        default=_nproc(),
        metavar="N",
        help=f"parallel episode workers (default: nproc = {_nproc()}; 0 also means nproc)",
    )
    parser.add_argument(
        "--tag-ids",
        type=int,
        nargs=2,
        default=DEFAULT_TAG_IDS,
        metavar=("A", "B"),
        help="ArUco marker IDs (default: 6 7)",
    )
    return parser


def _validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    expected_inputs = 1 if args.type == "single-arm" else 2
    if len(args.input) != expected_inputs:
        parser.error(
            f"--type {args.type} requires exactly {expected_inputs} input "
            f"director{'y' if expected_inputs == 1 else 'ies'}, got {len(args.input)}"
        )
    if args.tag_ids[0] == args.tag_ids[1]:
        parser.error("--tag-ids must contain two different marker IDs")
    try:
        validate_common_args(
            hz=float(args.hz),
            worker_num=int(args.worker_num),
        )
    except ValueError as exc:
        parser.error(str(exc))


def main(argv: Sequence[str] | None = None) -> None:
    parser = _create_parser()
    args = parser.parse_args(argv)
    _validate_args(parser, args)

    tag_ids = (int(args.tag_ids[0]), int(args.tag_ids[1]))

    try:
        arms = [discover_arm_dataset(path, tag_ids=tag_ids) for path in args.input]
        if args.type == "dual-arm":
            sides = [arm.side for arm in arms]
            if len(set(sides)) != 2:
                parser.error(
                    "dual-arm inputs must represent two different sides; "
                    f"detected: {', '.join(sides)}"
                )
            side_order = {"left": 0, "right": 1}
            arms.sort(key=lambda arm: (side_order.get(arm.side, 2), arm.side))

        build_hdf5(
            arms,
            args.output,
            dataset_type=args.type,
            hz=float(args.hz),
            tag_ids=tag_ids,
            worker_num=int(args.worker_num),
        )
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        parser.exit(1, f"error: {exc}\n")


if __name__ == "__main__":
    main()
