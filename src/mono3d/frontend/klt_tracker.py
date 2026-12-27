"""Pyramidal Lucas-Kanade (KLT) optical flow tracker with Forward-Backward consistency.

Tracks active keypoints with sub-pixel precision, rejects occluded/drifting tracks via
backward optical flow consistency (<1.0 px), replenishes under-populated grid cells
using GridFastDetector, and outputs C-contiguous SoA FeatureTracks.
"""

from __future__ import annotations

import cv2
import numpy as np

from mono3d.acquisition.calibration import undistort_points_sparse
from mono3d.config import FrontendConfig
from mono3d.contracts import CameraIntrinsics, FeatureTracks
from mono3d.frontend.grid_detector import GridFastDetector


class PyramidalKLTTracker:
    """Stateful 2D frontend producing contiguous SoA FeatureTracks at 30+ FPS."""

    def __init__(self, intrinsics: CameraIntrinsics, cfg: FrontendConfig) -> None:
        self.intrinsics = intrinsics
        self.cfg = cfg
        self._detector = GridFastDetector(intrinsics.width, intrinsics.height, cfg)
        self._win_size = (cfg.klt_win_size, cfg.klt_win_size)
        self._lk_params = dict(
            winSize=self._win_size,
            maxLevel=cfg.klt_max_level,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        )

        self._prev_gray: np.ndarray | None = None
        self._active_ids = np.empty(0, dtype=np.int32)
        self._active_uv = np.empty((0, 2), dtype=np.float32)
        self._active_ages = np.empty(0, dtype=np.uint16)
        self._active_intensities = np.empty(0, dtype=np.uint8)
        self._next_track_id: int = 1

    def reset(self) -> None:
        """Clear previous frame and active 2D tracks."""
        self._prev_gray = None
        self._active_ids = np.empty(0, dtype=np.int32)
        self._active_uv = np.empty((0, 2), dtype=np.float32)
        self._active_ages = np.empty(0, dtype=np.uint16)
        self._active_intensities = np.empty(0, dtype=np.uint8)

    def process_frame(self, gray: np.ndarray) -> FeatureTracks:
        """Track existing 2D points into gray, replenish if low, and undistort sparsely."""
        if self._prev_gray is not None and self._active_uv.shape[0] > 0:
            p0 = self._active_uv.reshape(-1, 1, 2)
            p1, st_fwd, _ = cv2.calcOpticalFlowPyrLK(
                self._prev_gray, gray, p0, None, **self._lk_params
            )
            p0_back, st_bwd, _ = cv2.calcOpticalFlowPyrLK(
                gray, self._prev_gray, p1, None, **self._lk_params
            )

            p1_2d = p1.reshape(-1, 2)
            p0_back_2d = p0_back.reshape(-1, 2)
            fb_err = np.linalg.norm(p0_back_2d - self._active_uv, axis=1)

            margin = float(self.cfg.border_margin_px)
            in_bounds = (
                (p1_2d[:, 0] >= margin)
                & (p1_2d[:, 0] < (self.intrinsics.width - margin))
                & (p1_2d[:, 1] >= margin)
                & (p1_2d[:, 1] < (self.intrinsics.height - margin))
            )
            good = (
                (st_fwd.reshape(-1) == 1)
                & (st_bwd.reshape(-1) == 1)
                & (fb_err <= self.cfg.klt_fb_max_err_px)
                & in_bounds
            )

            self._active_uv = np.ascontiguousarray(p1_2d[good], dtype=np.float32)
            self._active_ids = np.ascontiguousarray(self._active_ids[good], dtype=np.int32)
            self._active_ages = np.ascontiguousarray(
                np.minimum(65534, self._active_ages[good].astype(np.int32) + 1),
                dtype=np.uint16,
            )
            self._active_intensities = np.ascontiguousarray(
                self._active_intensities[good], dtype=np.uint8
            )

        # Replenish features when count drops below threshold
        if self._active_uv.shape[0] < self.cfg.replenish_threshold:
            needed = self.cfg.max_tracks - self._active_uv.shape[0]
            new_uv = self._detector.detect_new_features(gray, self._active_uv, max_new=needed)
            n_new = new_uv.shape[0]
            if n_new > 0:
                new_ids = np.arange(
                    self._next_track_id, self._next_track_id + n_new, dtype=np.int32
                )
                self._next_track_id += n_new
                new_ages = np.ones(n_new, dtype=np.uint16)
                ix = np.clip(np.round(new_uv[:, 0]).astype(np.int32), 0, self.intrinsics.width - 1)
                iy = np.clip(np.round(new_uv[:, 1]).astype(np.int32), 0, self.intrinsics.height - 1)
                new_int = gray[iy, ix].astype(np.uint8)

                if self._active_uv.shape[0] == 0:
                    self._active_uv = new_uv
                    self._active_ids = new_ids
                    self._active_ages = new_ages
                    self._active_intensities = new_int
                else:
                    self._active_uv = np.ascontiguousarray(
                        np.vstack([self._active_uv, new_uv]), dtype=np.float32
                    )
                    self._active_ids = np.ascontiguousarray(
                        np.concatenate([self._active_ids, new_ids]), dtype=np.int32
                    )
                    self._active_ages = np.ascontiguousarray(
                        np.concatenate([self._active_ages, new_ages]), dtype=np.uint16
                    )
                    self._active_intensities = np.ascontiguousarray(
                        np.concatenate([self._active_intensities, new_int]), dtype=np.uint8
                    )

        self._prev_gray = gray
        xy_norm = undistort_points_sparse(self._active_uv, self.intrinsics)

        return FeatureTracks(
            track_ids=self._active_ids.copy(),
            uv_px=self._active_uv.copy(),
            xy_norm=xy_norm,
            ages=self._active_ages.copy(),
            intensities=self._active_intensities.copy(),
        )
