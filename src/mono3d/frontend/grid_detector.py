"""FAST-9 feature detector with O(1) spatial grid bucketing and minimum-distance occupancy.

Designed for ARM Cortex-A caches: avoids O(N^2) pairwise radius suppression by quantizing
existing tracks onto a coarse integer occupancy grid and enforcing per-cell quotas across
an 8x6 image grid so PnP remains well-conditioned across the entire field of view.
"""

from __future__ import annotations

import math
import cv2
import numpy as np

from mono3d.config import FrontendConfig


class GridFastDetector:
    """Spatially bucketed FAST-9 detector with pre-allocated O(1) occupancy map."""

    def __init__(self, width: int, height: int, cfg: FrontendConfig) -> None:
        self.width = width
        self.height = height
        self.cfg = cfg
        self._fast = cv2.FastFeatureDetector_create(
            threshold=cfg.fast_threshold,
            nonmaxSuppression=True,
            type=cv2.FAST_FEATURE_DETECTOR_TYPE_9_16,
        )
        self._cell_w = width / float(cfg.grid_cols)
        self._cell_h = height / float(cfg.grid_rows)
        self._quota_per_cell = max(
            1, math.ceil(cfg.max_tracks / float(cfg.grid_cols * cfg.grid_rows))
        )
        self._occ_step = max(4, cfg.min_feature_dist_px)
        self._occ_rows = (height // self._occ_step) + 2
        self._occ_cols = (width // self._occ_step) + 2
        self._occ_grid = np.zeros((self._occ_rows, self._occ_cols), dtype=np.uint8)
        self._cell_counts = np.zeros((cfg.grid_rows, cfg.grid_cols), dtype=np.int32)

    def detect_new_features(
        self,
        gray: np.ndarray,
        existing_uv: np.ndarray,
        max_new: int,
    ) -> np.ndarray:
        """Detect up to max_new well-distributed 2D keypoints avoiding existing_uv."""
        if max_new <= 0:
            return np.empty((0, 2), dtype=np.float32)

        self._occ_grid.fill(0)
        self._cell_counts.fill(0)

        if existing_uv.shape[0] > 0:
            ox = np.clip((existing_uv[:, 0] / self._occ_step).astype(np.int32), 0, self._occ_cols - 1)
            oy = np.clip((existing_uv[:, 1] / self._occ_step).astype(np.int32), 0, self._occ_rows - 1)
            self._occ_grid[oy, ox] = 1

            cx = np.clip(
                (existing_uv[:, 0] / self._cell_w).astype(np.int32),
                0,
                self.cfg.grid_cols - 1,
            )
            cy = np.clip(
                (existing_uv[:, 1] / self._cell_h).astype(np.int32),
                0,
                self.cfg.grid_rows - 1,
            )
            np.add.at(self._cell_counts, (cy, cx), 1)

        keypoints = self._fast.detect(gray, None)
        if not keypoints:
            return np.empty((0, 2), dtype=np.float32)

        # Sort candidates descending by FAST corner response
        pts = np.array([kp.pt for kp in keypoints], dtype=np.float32)
        responses = np.array([kp.response for kp in keypoints], dtype=np.float32)
        order = np.argsort(-responses)
        pts = pts[order]

        margin = float(self.cfg.border_margin_px)
        valid_border = (
            (pts[:, 0] >= margin)
            & (pts[:, 0] < (self.width - margin))
            & (pts[:, 1] >= margin)
            & (pts[:, 1] < (self.height - margin))
        )
        pts = pts[valid_border]

        selected: list[np.ndarray] = []
        step = float(self._occ_step)
        cell_w = self._cell_w
        cell_h = self._cell_h
        max_col = self.cfg.grid_cols - 1
        max_row = self.cfg.grid_rows - 1
        quota = self._quota_per_cell
        occ = self._occ_grid
        counts = self._cell_counts

        for i in range(pts.shape[0]):
            if len(selected) >= max_new:
                break
            u = float(pts[i, 0])
            v = float(pts[i, 1])

            c_col = min(max_col, int(u / cell_w))
            c_row = min(max_row, int(v / cell_h))
            if counts[c_row, c_col] >= quota:
                continue

            o_col = int(u / step)
            o_row = int(v / step)
            # Check 3x3 neighborhood in coarse occupancy grid for minimum pixel spacing
            r0 = max(0, o_row - 1)
            r1 = min(self._occ_rows, o_row + 2)
            c0 = max(0, o_col - 1)
            c1 = min(self._occ_cols, o_col + 2)
            if np.any(occ[r0:r1, c0:c1]):
                continue

            occ[o_row, o_col] = 1
            counts[c_row, c_col] += 1
            selected.append(pts[i])

        if not selected:
            return np.empty((0, 2), dtype=np.float32)
        return np.ascontiguousarray(np.vstack(selected), dtype=np.float32)
