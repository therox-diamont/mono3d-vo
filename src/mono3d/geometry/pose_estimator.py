"""3D-2D Frame-to-Map camera pose tracking via AP3P RANSAC + Motion-only Bundle Adjustment.

Operates on undistorted virtual pinhole coordinates so OpenCV's native C++ RANSAC and
Levenberg-Marquardt solvers execute without iterative distortion overhead while preserving
exact pixel error thresholds and propagating the internal metric scale of the 3D map.
"""

from __future__ import annotations

import cv2
import numpy as np

from mono3d.config import TrackingConfig
from mono3d.contracts import CameraIntrinsics, PoseEstimate, TrackingState


class PnPPoseEstimator:
    """Estimates 6-DoF World-to-Camera pose from active 3D map points and 2D tracks."""

    def __init__(self, intrinsics: CameraIntrinsics, cfg: TrackingConfig) -> None:
        self.intrinsics = intrinsics
        self.cfg = cfg
        self._zero_dist = np.zeros(5, dtype=np.float64)

    def estimate_pose(
        self,
        pts_3d_w: np.ndarray,
        xy_norm_2d: np.ndarray,
        matched_track_ids: np.ndarray,
        prior_pose: PoseEstimate | None = None,
    ) -> PoseEstimate:
        """Run AP3P RANSAC followed by Levenberg-Marquardt 6-DoF pose refinement."""
        n_corr = pts_3d_w.shape[0]
        if n_corr < self.cfg.min_pnp_correspondences:
            fallback_R = prior_pose.R_cw if prior_pose is not None else np.eye(3)
            fallback_t = prior_pose.t_cw if prior_pose is not None else np.zeros(3)
            return PoseEstimate(
                R_cw=fallback_R,
                t_cw=fallback_t,
                state=TrackingState.LOST,
                num_inliers=0,
            )

        # Convert undistorted normalized coordinates to virtual undistorted pinhole pixels
        uv_undist = np.empty((n_corr, 2), dtype=np.float64)
        uv_undist[:, 0] = xy_norm_2d[:, 0] * self.intrinsics.fx + self.intrinsics.cx
        uv_undist[:, 1] = xy_norm_2d[:, 1] * self.intrinsics.fy + self.intrinsics.cy
        obj_pts = np.ascontiguousarray(pts_3d_w, dtype=np.float64)

        use_guess = False
        rvec_init = np.zeros((3, 1), dtype=np.float64)
        tvec_init = np.zeros((3, 1), dtype=np.float64)
        if prior_pose is not None and prior_pose.state == TrackingState.TRACKING:
            rvec_init, _ = cv2.Rodrigues(prior_pose.R_cw)
            tvec_init = prior_pose.t_cw.reshape(3, 1).copy()
            use_guess = True

        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            objectPoints=obj_pts,
            imagePoints=uv_undist,
            cameraMatrix=self.intrinsics.K,
            distCoeffs=self._zero_dist,
            rvec=rvec_init,
            tvec=tvec_init,
            useExtrinsicGuess=use_guess,
            iterationsCount=self.cfg.pnp_max_iterations,
            reprojectionError=self.cfg.pnp_ransac_thresh_px,
            confidence=0.995,
            flags=cv2.SOLVEPNP_AP3P,
        )

        if not ok or inliers is None or inliers.shape[0] < self.cfg.min_valid_inliers:
            fallback_R = prior_pose.R_cw if prior_pose is not None else np.eye(3)
            fallback_t = prior_pose.t_cw if prior_pose is not None else np.zeros(3)
            return PoseEstimate(
                R_cw=fallback_R,
                t_cw=fallback_t,
                state=TrackingState.LOST,
                num_inliers=0 if inliers is None else int(inliers.shape[0]),
            )

        inl_idx = inliers.reshape(-1)
        obj_inl = np.ascontiguousarray(obj_pts[inl_idx], dtype=np.float64)
        img_inl = np.ascontiguousarray(uv_undist[inl_idx], dtype=np.float64)

        # Motion-only Bundle Adjustment (native C++ Levenberg-Marquardt in OpenCV)
        rvec, tvec = cv2.solvePnPRefineLM(
            objectPoints=obj_inl,
            imagePoints=img_inl,
            cameraMatrix=self.intrinsics.K,
            distCoeffs=self._zero_dist,
            rvec=rvec,
            tvec=tvec,
        )

        R_cw, _ = cv2.Rodrigues(rvec)
        t_cw = tvec.reshape(3)

        # Re-evaluate true post-LM inliers and RMSE
        pts_c = (obj_pts @ R_cw.T) + t_cw
        z = pts_c[:, 2]
        valid_z = z > 1e-4
        safe_z = np.where(valid_z, z, 1.0)
        u_proj = self.intrinsics.fx * (pts_c[:, 0] / safe_z) + self.intrinsics.cx
        v_proj = self.intrinsics.fy * (pts_c[:, 1] / safe_z) + self.intrinsics.cy
        err_px = np.hypot(u_proj - uv_undist[:, 0], v_proj - uv_undist[:, 1])

        post_inl = valid_z & (err_px <= self.cfg.pnp_ransac_thresh_px)
        n_post = int(np.count_nonzero(post_inl))
        if n_post < self.cfg.min_valid_inliers:
            return PoseEstimate(
                R_cw=R_cw,
                t_cw=t_cw,
                state=TrackingState.LOST,
                num_inliers=n_post,
            )

        rmse = float(np.sqrt(np.mean(err_px[post_inl] ** 2)))
        return PoseEstimate(
            R_cw=R_cw,
            t_cw=t_cw,
            state=TrackingState.TRACKING,
            num_inliers=n_post,
            reproj_rmse_px=rmse,
            inlier_track_ids=np.ascontiguousarray(matched_track_ids[post_inl], dtype=np.int32),
        )
