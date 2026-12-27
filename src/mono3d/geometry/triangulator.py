"""Stateless DLT 2-view triangulation and 4-stage geometric outlier rejection.

Enforces:
1. Bilateral cheirality (Z_c1 > 0 and Z_c2 > 0).
2. Minimum ray intersection parallax angle (rejects nearly parallel rays).
3. Bilateral pixel reprojection error bound in both cameras.
4. Canonical depth bounds [min_depth, max_depth].
"""

from __future__ import annotations

import cv2
import numpy as np

from mono3d.config import TriangulationConfig
from mono3d.contracts import CameraIntrinsics, CandidatePoints3D


def triangulate_two_views(
    R_cw1: np.ndarray,
    t_cw1: np.ndarray,
    R_cw2: np.ndarray,
    t_cw2: np.ndarray,
    xy_norm1: np.ndarray,
    xy_norm2: np.ndarray,
    track_ids: np.ndarray,
    intensities: np.ndarray,
    intrinsics: CameraIntrinsics,
    cfg: TriangulationConfig,
    enforce_depth_bounds: bool = True,
) -> CandidatePoints3D:
    """Triangulate matched normalized 2D rays between two camera poses and filter outliers."""
    n_pts = xy_norm1.shape[0]
    if n_pts == 0:
        return CandidatePoints3D.empty()

    P1 = np.hstack([R_cw1, t_cw1.reshape(3, 1)]).astype(np.float64)
    P2 = np.hstack([R_cw2, t_cw2.reshape(3, 1)]).astype(np.float64)

    pts1 = np.ascontiguousarray(xy_norm1.T, dtype=np.float64)  # (2, N)
    pts2 = np.ascontiguousarray(xy_norm2.T, dtype=np.float64)  # (2, N)

    pts4d = cv2.triangulatePoints(P1, P2, pts1, pts2)  # (4, N)
    w = pts4d[3, :]
    valid_w = np.abs(w) > 1e-9
    if not np.any(valid_w):
        return CandidatePoints3D.empty()

    # Replace invalid homogeneous denominators safely before masking
    safe_w = np.where(valid_w, w, 1.0)
    xyz_w = (pts4d[:3, :] / safe_w).T  # (N, 3) float64

    # 1) Bilateral cheirality in both camera frames
    xyz_c1 = (xyz_w @ R_cw1.T) + t_cw1
    xyz_c2 = (xyz_w @ R_cw2.T) + t_cw2
    z1 = xyz_c1[:, 2]
    z2 = xyz_c2[:, 2]
    cheiral_ok = valid_w & (z1 > 1e-4) & (z2 > 1e-4)
    if not np.any(cheiral_ok):
        return CandidatePoints3D.empty()

    # 2) Ray parallax angle between optical centers C1 and C2
    C1_w = -(R_cw1.T @ t_cw1)
    C2_w = -(R_cw2.T @ t_cw2)
    v1 = xyz_w - C1_w
    v2 = xyz_w - C2_w
    n1 = np.linalg.norm(v1, axis=1)
    n2 = np.linalg.norm(v2, axis=1)
    denom = np.maximum(n1 * n2, 1e-12)
    cos_par = np.clip(np.sum(v1 * v2, axis=1) / denom, -1.0, 1.0)
    parallax_deg = np.degrees(np.arccos(cos_par))

    # 3) Bilateral pixel reprojection error (computed in undistorted pinhole pixel scale)
    safe_z1 = np.where(z1 > 1e-6, z1, 1.0)
    safe_z2 = np.where(z2 > 1e-6, z2, 1.0)
    fx, fy = intrinsics.fx, intrinsics.fy

    dx1 = fx * ((xyz_c1[:, 0] / safe_z1) - xy_norm1[:, 0])
    dy1 = fy * ((xyz_c1[:, 1] / safe_z1) - xy_norm1[:, 1])
    err1 = np.hypot(dx1, dy1)

    dx2 = fx * ((xyz_c2[:, 0] / safe_z2) - xy_norm2[:, 0])
    dy2 = fy * ((xyz_c2[:, 1] / safe_z2) - xy_norm2[:, 1])
    err2 = np.hypot(dx2, dy2)
    max_err = np.maximum(err1, err2)

    keep = (
        cheiral_ok
        & (parallax_deg >= cfg.min_parallax_deg)
        & (max_err <= cfg.max_reproj_err_px)
    )
    if enforce_depth_bounds:
        keep &= (z2 >= cfg.min_depth) & (z2 <= cfg.max_depth)

    if not np.any(keep):
        return CandidatePoints3D.empty()

    return CandidatePoints3D(
        xyz_w=np.ascontiguousarray(xyz_w[keep], dtype=np.float32),
        track_ids=np.ascontiguousarray(track_ids[keep], dtype=np.int32),
        intensities=np.ascontiguousarray(intensities[keep], dtype=np.uint8),
        parallax_deg=np.ascontiguousarray(parallax_deg[keep], dtype=np.float32),
        reproj_err_px=np.ascontiguousarray(max_err[keep], dtype=np.float32),
    )
