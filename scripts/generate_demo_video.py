#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.camera.synthetic_source import SyntheticSource


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a ParkSense synthetic parking-lot video.")
    parser.add_argument("--output", default="data/videos/parksense-demo.mp4")
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument("--fps", type=int, default=10)
    args = parser.parse_args()
    if args.seconds < 1 or args.fps < 1:
        parser.error("seconds and fps must be positive")
    root = ROOT
    destination = (root / args.output).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    source = SyntheticSource(fps=args.fps)
    writer = cv2.VideoWriter(str(destination), cv2.VideoWriter_fourcc(*"mp4v"), args.fps,
                             (source.WIDTH, source.HEIGHT))
    if not writer.isOpened():
        raise RuntimeError(f"Could not create video: {destination}")
    total = args.seconds * args.fps
    for frame_number in range(total):
        source.frame_number = frame_number + 1
        writer.write(source.render(source.current_occupancy()))
    writer.release()
    print(f"Generated {total} frames: {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
