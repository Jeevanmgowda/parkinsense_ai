#!/usr/bin/env python3
from __future__ import annotations

import argparse
import cv2


def main() -> int:
    parser = argparse.ArgumentParser(description="Check local camera device availability.")
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()
    capture = cv2.VideoCapture(args.index)
    try:
        if not capture.isOpened():
            print(f"Camera {args.index} could not be opened.")
            print("Check USB connection, Linux camera permissions, and whether another process is using it.")
            return 1
        ok, frame = capture.read()
        if not ok or frame is None:
            print(f"Camera {args.index} opened but did not return a frame.")
            return 1
        height, width = frame.shape[:2]
        print(f"Camera {args.index} is working: {width}x{height}")
        return 0
    finally:
        capture.release()


if __name__ == "__main__":
    raise SystemExit(main())
