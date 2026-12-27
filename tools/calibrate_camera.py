#!/usr/bin/env python3
"""Standalone camera calibration utility (checkerboard) for deferred PC webcam calibration.

Usage examples:
  # 1) Interactive live PC webcam capture (press SPACE to grab views, 'c' to calibrate):
  python tools/calibrate_camera.py --webcam 0 --cols 9 --rows 6 --square-mm 25.0

  # 2) Offline calibration from a folder of checkerboard images:
  python tools/calibrate_camera.py --images-dir ./calib_shots --cols 9 --rows 6 --square-mm 25.0
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from mono3d.acquisition.calibration import (  # noqa: E402
    calibrate_from_checkerboard_frames,
    save_intrinsics_yaml,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calibrate webcam intrinsics K and distortion D.")
    parser.add_argument("--webcam", type=int, default=0, help="Webcam index for live capture.")
    parser.add_argument("--images-dir", type=str, default=None, help="Directory of saved calibration images.")
    parser.add_argument("--width", type=int, default=640, help="Capture width.")
    parser.add_argument("--height", type=int, default=480, help="Capture height.")
    parser.add_argument("--cols", type=int, default=9, help="Inner checkerboard columns.")
    parser.add_argument("--rows", type=int, default=6, help="Inner checkerboard rows.")
    parser.add_argument("--square-mm", type=float, default=25.0, help="Checkerboard square size in mm.")
    parser.add_argument(
        "--output",
        type=str,
        default=str(REPO_ROOT / "configs" / "camera_intrinsics.yaml"),
        help="Destination YAML file.",
    )
    return parser.parse_args()


def collect_from_webcam(device: int, width: int, height: int, cols: int, rows: int) -> list[np.ndarray]:
    cap = cv2.VideoCapture(device)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open webcam {device}.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    captured: list[np.ndarray] = []
    print(
        f"[Calibrator] Showing webcam {device} ({width}x{height}). "
        "Press [SPACE] to capture a checkerboard view (12-20 recommended), [C] to compute, [Q] to quit."
    )
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        if (frame.shape[1], frame.shape[0]) != (width, height):
            frame = cv2.resize(frame, (width, height))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        vis = frame.copy()
        found, corners = cv2.findChessboardCorners(
            gray, (cols, rows), cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_FAST_CHECK
        )
        if found:
            cv2.drawChessboardCorners(vis, (cols, rows), corners, found)
        cv2.putText(
            vis,
            f"Captured views: {len(captured)} | Found: {found}",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (40, 230, 40) if found else (40, 180, 255),
            2,
        )
        cv2.imshow("Mono3D Webcam Calibration", vis)
        key = cv2.waitKey(15) & 0xFF
        if key == ord(" ") and found:
            captured.append(gray)
            print(f"  + Captured view #{len(captured)}")
        elif key in (ord("c"), ord("C")) and len(captured) >= 4:
            break
        elif key in (ord("q"), ord("Q"), 27):
            break

    cap.release()
    cv2.destroyAllWindows()
    return captured


def main() -> int:
    args = parse_args()
    frames: list[np.ndarray] = []
    if args.images_dir:
        folder = Path(args.images_dir)
        exts = {".png", ".jpg", ".jpeg", ".bmp"}
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() in exts:
                img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    frames.append(img)
    else:
        frames = collect_from_webcam(args.webcam, args.width, args.height, args.cols, args.rows)

    if len(frames) < 4:
        print(f"[Calibrator] Aborted: need at least 4 valid views (got {len(frames)}).")
        return 1

    intrinsics, rms, n_used = calibrate_from_checkerboard_frames(
        frames,
        board_inner_corners=(args.cols, args.rows),
        square_size_m=args.square_mm * 1e-3,
    )
    save_intrinsics_yaml(intrinsics, args.output, rms_reproj_err_px=rms)
    print(f"[Calibrator] Success! Used {n_used} views | RMS error = {rms:.3f} px")
    print(f"[Calibrator] Saved intrinsics to: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
