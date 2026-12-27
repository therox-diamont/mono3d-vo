"""Camera calibration loader, heuristic uncalibrated fallback, sparse 2D undistortion,
and checkerboard calibration routines.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence
import cv2
import numpy as np
import yaml

from mono3d.contracts import CameraIntrinsics

logger = logging.getLogger(__name__)


def load_or_estimate_intrinsics(
    intrinsics_path: str | Path | None,
    width: int,
    height: int,
    assumed_hfov_deg: float = 62.0,
) -> CameraIntrinsics:
    """Load camera intrinsics from YAML if available; otherwise build a pinhole estimate.

    Automatically scales K if the YAML calibration resolution differs from (width, height)
    with matching aspect ratio.
    """
    if intrinsics_path is not None:
        p = Path(intrinsics_path)
        if p.is_file():
            data = yaml.safe_load(p.read_text(encoding="utf-8"))
            cal_w = int(data["image_width"])
            cal_h = int(data["image_height"])
            K = np.array(data["camera_matrix"], dtype=np.float64).reshape(3, 3)
            dist = np.array(data.get("dist_coeffs", [0.0] * 5), dtype=np.float64).reshape(-1)
            if (cal_w, cal_h) != (width, height):
                sx = width / float(cal_w)
                sy = height / float(cal_h)
                K[0, 0] *= sx
                K[0, 2] *= sx
                K[1, 1] *= sy
                K[1, 2] *= sy
            logger.info("Loaded calibrated intrinsics from %s (%dx%d)", p, width, height)
            return CameraIntrinsics(
                width=width,
                height=height,
                K=K,
                dist_coeffs=dist,
                is_calibrated=True,
                assumed_hfov_deg=assumed_hfov_deg,
            )

    logger.warning(
        "No calibration file found at '%s'. Using uncalibrated pinhole approximation "
        "(%dx%d, HFOV=%.1f deg). Run tools/calibrate_camera.py later for metric lens correction.",
        intrinsics_path,
        width,
        height,
        assumed_hfov_deg,
    )
    return CameraIntrinsics.from_approximate_fov(
        width=width, height=height, hfov_deg=assumed_hfov_deg
    )


def save_intrinsics_yaml(
    intrinsics: CameraIntrinsics,
    output_path: str | Path,
    rms_reproj_err_px: float | None = None,
) -> None:
    """Persist calibrated CameraIntrinsics to YAML."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, object] = {
        "image_width": int(intrinsics.width),
        "image_height": int(intrinsics.height),
        "camera_matrix": intrinsics.K.tolist(),
        "dist_coeffs": intrinsics.dist_coeffs.tolist(),
    }
    if rms_reproj_err_px is not None:
        payload["rms_reproj_err_px"] = round(float(rms_reproj_err_px), 4)
    out.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def undistort_points_sparse(
    uv_px: np.ndarray, intrinsics: CameraIntrinsics
) -> np.ndarray:
    """Convert N raw 2D pixel coordinates into undistorted normalized camera coordinates (x, y).

    Avoids full-frame cv::remap (saving ~90% memory bandwidth on embedded ARM).
    When distortion coefficients are all zero, executes pure vectorized affine normalization.
    """
    pts = np.ascontiguousarray(uv_px, dtype=np.float32).reshape(-1, 2)
    if pts.shape[0] == 0:
        return np.empty((0, 2), dtype=np.float32)

    if not intrinsics.has_distortion:
        xy = np.empty_like(pts, dtype=np.float32)
        xy[:, 0] = (pts[:, 0] - np.float32(intrinsics.cx)) * np.float32(1.0 / intrinsics.fx)
        xy[:, 1] = (pts[:, 1] - np.float32(intrinsics.cy)) * np.float32(1.0 / intrinsics.fy)
        return xy

    undist = cv2.undistortPoints(
        pts.reshape(-1, 1, 2),
        cameraMatrix=intrinsics.K,
        distCoeffs=intrinsics.dist_coeffs,
    )
    return np.ascontiguousarray(undist.reshape(-1, 2), dtype=np.float32)


def calibrate_from_checkerboard_frames(
    gray_frames: Sequence[np.ndarray],
    board_inner_corners: tuple[int, int] = (9, 6),
    square_size_m: float = 0.025,
) -> tuple[CameraIntrinsics, float, int]:
    """Calibrate intrinsics K and 5-param distortion D from grayscale checkerboard images.

    Returns (CameraIntrinsics, rms_error_px, num_valid_views).
    """
    if not gray_frames:
        raise ValueError("No frames supplied for calibration.")

    cols, rows = board_inner_corners
    objp = np.zeros((rows * cols, 3), dtype=np.float32)
    grid = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2).astype(np.float32)
    objp[:, :2] = grid * float(square_size_m)

    obj_points: list[np.ndarray] = []
    img_points: list[np.ndarray] = []
    h, w = gray_frames[0].shape[:2]
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE

    for gray in gray_frames:
        if gray.ndim == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(gray, (cols, rows), flags)
        if found:
            refined = cv2.cornerSubPix(gray, corners, (7, 7), (-1, -1), criteria)
            obj_points.append(objp)
            img_points.append(refined)

    if len(obj_points) < 4:
        raise RuntimeError(
            f"Only {len(obj_points)} valid checkerboard views detected (minimum 4 required)."
        )

    rms, K, dist, _, _ = cv2.calibrateCamera(
        obj_points, img_points, (w, h), None, None
    )
    intrinsics = CameraIntrinsics(
        width=w,
        height=h,
        K=K,
        dist_coeffs=dist.reshape(-1)[:5],
        is_calibrated=True,
    )
    return intrinsics, float(rms), len(obj_points)
