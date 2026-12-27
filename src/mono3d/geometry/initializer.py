"""Two-view monocular bootstrapping with degeneracy protection and canonical Z_med=1.0 scaling.

Waits for sufficient translational baseline (median pixel displacement & ray parallax),
recovers relative pose via 5-point Essential Matrix RANSAC, validates bilateral cheirality,
and normalizes both the initial 3D point cloud and translation vector so median depth = 1.0.
"""

from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np

from mono3d.config import BootstrapConfig, TriangulationConfig
from mono3d.contracts import (
    CameraIntrinsics,
    CandidatePoints3D,
    FeatureTracks,
    KeyframeRecord,
)
from mono3d.geometry.triangulator import triangulate_two_views


@dataclass(slots=True)
class BootstrapResult:
    """Output produced once two-view monocular initialization succeeds."""

    kf0: KeyframeRecord
    kf1: KeyframeRecord
    initial_points: CandidatePoints3D


class MonocularInitializer:
    """Stateful two-view bootstrapper guarding against pure rotation / zero parallax."""

    def __init__(
        self,
        intrinsics: CameraIntrinsics,
        cfg: BootstrapConfig,
        tri_cfg: TriangulationConfig,
    ) -> None:
        self.intrinsics = intrinsics
        self.cfg = cfg
        self._boot_tri_cfg = TriangulationConfig(
            min_parallax_deg=cfg.min_median_parallax_deg * 0.75,
            max_reproj_err_px=cfg.max_reproj_err_px,
            min_depth=tri_cfg.min_depth,
            max_depth=tri_cfg.max_depth,
        )
        self._ref_frame_id: int | None = None
        self._ref_tracks: FeatureTracks | None = None

    @property
    def has_reference(self) -> bool:
        return self._ref_tracks is not None

    def reset(self) -> None:
        self._ref_frame_id = None
        self._ref_tracks = None

    def step(self, frame_id: int, tracks: FeatureTracks) -> BootstrapResult | None:
        """Attempt initialization between stored reference frame F_0 and current frame F_k."""
        if self._ref_tracks is None:
            if tracks.count >= self.cfg.min_ref_features:
                self._ref_frame_id = frame_id
                self._ref_tracks = tracks
            return None

        # Intersect track_ids between reference F_0 and current F_k
        common_ids, idx0, idx1 = np.intersect1d(
            self._ref_tracks.track_ids,
            tracks.track_ids,
            assume_unique=True,
            return_indices=True,
        )
        n_common = common_ids.shape[0]
        if n_common < self.cfg.min_tracked_correspondences:
            # Lost too many initial tracks before achieving baseline -> re-latch reference
            if tracks.count >= self.cfg.min_ref_features:
                self._ref_frame_id = frame_id
                self._ref_tracks = tracks
            else:
                self.reset()
            return None

        uv0 = self._ref_tracks.uv_px[idx0]
        uv1 = tracks.uv_px[idx1]
        disp = np.linalg.norm(uv1 - uv0, axis=1)
        if float(np.median(disp)) < self.cfg.min_median_disp_px:
            # Insufficient visual displacement yet; continue tracking
            return None

        xy0 = self._ref_tracks.xy_norm[idx0].astype(np.float64)
        xy1 = tracks.xy_norm[idx1].astype(np.float64)
        norm_thresh = self.cfg.ransac_thresh_px / self.intrinsics.mean_focal

        E, mask_e = cv2.findEssentialMat(
            xy0,
            xy1,
            focal=1.0,
            pp=(0.0, 0.0),
            method=cv2.RANSAC,
            prob=0.999,
            threshold=norm_thresh,
        )
        if E is None or E.shape != (3, 3) or mask_e is None:
            return None

        n_ess_inliers = int(np.count_nonzero(mask_e))
        if n_ess_inliers < max(30, self.cfg.min_tracked_correspondences // 2):
            return None

        n_cheiral, R_10, t_10, mask_pose = cv2.recoverPose(
            E, xy0, xy1, focal=1.0, pp=(0.0, 0.0), mask=mask_e
        )
        cheirality_ratio = float(n_cheiral) / float(max(1, n_ess_inliers))
        if cheirality_ratio < self.cfg.min_cheirality_ratio:
            return None

        inl = mask_pose.reshape(-1) > 0
        R_0 = np.eye(3, dtype=np.float64)
        t_0 = np.zeros(3, dtype=np.float64)
        R_1 = np.ascontiguousarray(R_10, dtype=np.float64)
        t_1 = np.ascontiguousarray(t_10.reshape(3), dtype=np.float64)

        # Triangulate without depth cap first (before Z_med=1.0 canonical normalization)
        tri = triangulate_two_views(
            R_cw1=R_0,
            t_cw1=t_0,
            R_cw2=R_1,
            t_cw2=t_1,
            xy_norm1=xy0[inl],
            xy_norm2=xy1[inl],
            track_ids=common_ids[inl],
            intensities=tracks.intensities[idx1][inl],
            intrinsics=self.intrinsics,
            cfg=self._boot_tri_cfg,
            enforce_depth_bounds=False,
        )
        if tri.count < 30:
            return None

        med_parallax = float(np.median(tri.parallax_deg))
        if med_parallax < self.cfg.min_median_parallax_deg:
            return None

        # Canonical scale normalization: set median depth in KF0 (World Z) to 1.0
        z_med = float(np.median(tri.xyz_w[:, 2]))
        if z_med <= 1e-4 or not np.isfinite(z_med):
            return None

        inv_scale = 1.0 / z_med
        xyz_norm = (tri.xyz_w.astype(np.float64) * inv_scale).astype(np.float32)
        t_1_norm = t_1 * inv_scale

        # Enforce depth bounds after canonical normalization
        z_c0 = xyz_norm[:, 2]
        depth_ok = (z_c0 >= self._boot_tri_cfg.min_depth) & (z_c0 <= self._boot_tri_cfg.max_depth)
        if int(np.count_nonzero(depth_ok)) < 25:
            return None

        norm_points = CandidatePoints3D(
            xyz_w=np.ascontiguousarray(xyz_norm[depth_ok], dtype=np.float32),
            track_ids=np.ascontiguousarray(tri.track_ids[depth_ok], dtype=np.int32),
            intensities=np.ascontiguousarray(tri.intensities[depth_ok], dtype=np.uint8),
            parallax_deg=np.ascontiguousarray(tri.parallax_deg[depth_ok], dtype=np.float32),
            reproj_err_px=np.ascontiguousarray(tri.reproj_err_px[depth_ok], dtype=np.float32),
        )

        assert self._ref_frame_id is not None
        kf0 = KeyframeRecord(
            kf_id=0,
            frame_id=self._ref_frame_id,
            R_cw=R_0,
            t_cw=t_0,
            track_ids=self._ref_tracks.track_ids,
            uv_px=self._ref_tracks.uv_px,
            xy_norm=self._ref_tracks.xy_norm,
            intensities=self._ref_tracks.intensities,
        )
        kf1 = KeyframeRecord(
            kf_id=1,
            frame_id=frame_id,
            R_cw=R_1,
            t_cw=t_1_norm,
            track_ids=tracks.track_ids,
            uv_px=tracks.uv_px,
            xy_norm=tracks.xy_norm,
            intensities=tracks.intensities,
        )
        self.reset()
        return BootstrapResult(kf0=kf0, kf1=kf1, initial_points=norm_points)
