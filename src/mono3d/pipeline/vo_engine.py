"""Real-time Visual Odometry & Sparse 3D Reconstruction Engine (M1..M5 orchestrator).

Strictly decoupled from any GUI or WebGL renderer: emits immutable TelemetrySnapshots
into an optional non-blocking sink callback.
"""

from __future__ import annotations

from collections import deque
import os
import time
from typing import Callable
import cv2
import numpy as np

from mono3d.config import PipelineConfig
from mono3d.contracts import (
    CameraIntrinsics,
    FeatureTracks,
    FramePacket,
    KeyframeRecord,
    PoseEstimate,
    StageTimingsMs,
    TelemetrySnapshot,
    TrackingState,
)
from mono3d.frontend.klt_tracker import PyramidalKLTTracker
from mono3d.geometry.initializer import MonocularInitializer
from mono3d.geometry.local_ba import run_sliding_window_ba
from mono3d.geometry.pose_estimator import PnPPoseEstimator
from mono3d.geometry.triangulator import triangulate_two_views
from mono3d.mapping.bounded_map import BoundedMapManager
from mono3d.mapping.keyframe_policy import (
    find_redundant_keyframe_index,
    should_insert_keyframe,
)


def _current_rss_mb() -> float:
    """Fast Linux / cross-platform process RSS memory measurement in MiB."""
    try:
        with open("/proc/self/statm", "r", encoding="ascii") as f:
            parts = f.read().split()
            rss_pages = int(parts[1])
            page_size = os.sysconf("SC_PAGE_SIZE")
            return (rss_pages * page_size) / (1024.0 * 1024.0)
    except OSError:
        import resource

        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return float(ru) / 1024.0


class MonocularVOEngine:
    """End-to-end geometric monocular 3D reconstruction engine."""

    def __init__(
        self,
        intrinsics: CameraIntrinsics,
        cfg: PipelineConfig | None = None,
        telemetry_sink: Callable[[TelemetrySnapshot], None] | None = None,
        encode_preview_jpeg: bool = False,
    ) -> None:
        self.intrinsics = intrinsics
        self.cfg = cfg or PipelineConfig()
        self._sink = telemetry_sink
        self._encode_jpeg = encode_preview_jpeg

        self.tracker = PyramidalKLTTracker(intrinsics, self.cfg.frontend)
        self.initializer = MonocularInitializer(
            intrinsics, self.cfg.bootstrap, self.cfg.triangulation
        )
        self.pose_estimator = PnPPoseEstimator(intrinsics, self.cfg.tracking)
        self.map_mgr = BoundedMapManager(self.cfg.memory)

        self.state = TrackingState.WAIT_REF
        self.current_pose = PoseEstimate.identity(TrackingState.WAIT_REF)
        self._next_kf_id: int = 0
        self._ref_kf_inliers: int = 1
        self._lost_streak: int = 0
        self._fps_timestamps: deque[float] = deque(maxlen=30)

    def reset(self) -> None:
        """Reset full VO state and pre-allocated map buffers cleanly."""
        self.tracker.reset()
        self.initializer.reset()
        self.map_mgr.reset()
        self.state = TrackingState.WAIT_REF
        self.current_pose = PoseEstimate.identity(TrackingState.WAIT_REF)
        self._next_kf_id = 0
        self._ref_kf_inliers = 1
        self._lost_streak = 0

    def process_frame(
        self, packet: FramePacket, acquisition_ms: float = 0.0
    ) -> PoseEstimate:
        """Execute one deterministic real-time frame cycle across M2 -> M3 -> M4 -> M5."""
        t_start = time.perf_counter()
        timings = StageTimingsMs(acquisition_ms=acquisition_ms)

        # M2: 2D Frontend (shared image pyramid + KLT FB + Grid FAST-9 + sparse undistort)
        t0 = time.perf_counter()
        tracks = self.tracker.process_frame(packet.gray)
        timings.frontend_ms = (time.perf_counter() - t0) * 1000.0

        # M3 / M4 / M5: State machine
        t1 = time.perf_counter()
        if self.state in (TrackingState.WAIT_REF, TrackingState.INITIALIZING):
            self._step_bootstrap(packet.frame_id, tracks, timings)
        else:
            self._step_tracking(packet.frame_id, tracks, timings)

        now = time.perf_counter()
        timings.total_ms = acquisition_ms + (now - t_start) * 1000.0
        self._fps_timestamps.append(now)

        if self._sink is not None:
            snapshot = self._build_snapshot(packet, tracks, timings)
            self._sink(snapshot)

        return self.current_pose

    def _step_bootstrap(
        self, frame_id: int, tracks: FeatureTracks, timings: StageTimingsMs
    ) -> None:
        t0 = time.perf_counter()
        boot = self.initializer.step(frame_id, tracks)
        timings.pose_ms = (time.perf_counter() - t0) * 1000.0

        if boot is None:
            self.state = (
                TrackingState.INITIALIZING
                if self.initializer.has_reference
                else TrackingState.WAIT_REF
            )
            self.current_pose = PoseEstimate.identity(self.state)
            return

        # Initialization succeeded -> populate initial map with canonical Z_med=1.0 scale
        t_map = time.perf_counter()
        boot.kf0.kf_id = self._next_kf_id
        self._next_kf_id += 1
        boot.kf1.kf_id = self._next_kf_id
        self._next_kf_id += 1

        self.map_mgr.add_keyframe(boot.kf0)
        self.map_mgr.add_keyframe(boot.kf1)
        self.map_mgr.insert_points(boot.initial_points, confirm_immediately=True)

        self.map_mgr.append_trajectory_point(boot.kf0.camera_center_w)
        self.map_mgr.append_trajectory_point(boot.kf1.camera_center_w)

        self.state = TrackingState.TRACKING
        self._lost_streak = 0
        self._ref_kf_inliers = max(1, boot.initial_points.count)
        self.current_pose = PoseEstimate(
            R_cw=boot.kf1.R_cw,
            t_cw=boot.kf1.t_cw,
            state=TrackingState.TRACKING,
            num_inliers=boot.initial_points.count,
            reproj_rmse_px=float(np.sqrt(np.mean(boot.initial_points.reproj_err_px**2))),
            inlier_track_ids=boot.initial_points.track_ids,
        )
        timings.mapping_ms = (time.perf_counter() - t_map) * 1000.0

    def _step_tracking(
        self, frame_id: int, tracks: FeatureTracks, timings: StageTimingsMs
    ) -> None:
        t_pnp = time.perf_counter()
        pts_3d, xy_2d, matched_tids = self.map_mgr.match_tracks_for_pnp(
            tracks.track_ids, tracks.xy_norm
        )
        pose = self.pose_estimator.estimate_pose(
            pts_3d_w=pts_3d,
            xy_norm_2d=xy_2d,
            matched_track_ids=matched_tids,
            prior_pose=self.current_pose,
        )
        timings.pose_ms = (time.perf_counter() - t_pnp) * 1000.0

        if pose.state != TrackingState.TRACKING:
            self._lost_streak += 1
            self.state = TrackingState.LOST
            self.current_pose = pose
            if self._lost_streak >= self.cfg.tracking.max_lost_frames_before_reset:
                # Graceful window reset to re-bootstrap without crashing or leaking RAM
                self.reset()
            return

        self._lost_streak = 0
        self.state = TrackingState.TRACKING
        self.current_pose = pose

        t_map = time.perf_counter()
        self.map_mgr.append_trajectory_point(pose.camera_center_w)
        self.map_mgr.update_observations_and_cull(
            visible_track_ids=tracks.track_ids,
            inlier_track_ids=pose.inlier_track_ids,
        )

        last_kf = self.map_mgr.keyframes[-1]
        if should_insert_keyframe(
            frame_id=frame_id,
            last_kf=last_kf,
            ref_kf_inliers=self._ref_kf_inliers,
            pose=pose,
            tracks=tracks,
            mapped_track_ids=self.map_mgr.mapped_track_ids,
            cfg=self.cfg.keyframe,
        ):
            self._insert_new_keyframe(frame_id, pose, tracks, timings)

        timings.mapping_ms = (time.perf_counter() - t_map) * 1000.0 - timings.local_ba_ms

    def _insert_new_keyframe(
        self,
        frame_id: int,
        pose: PoseEstimate,
        tracks: FeatureTracks,
        timings: StageTimingsMs,
    ) -> None:
        new_kf = KeyframeRecord(
            kf_id=self._next_kf_id,
            frame_id=frame_id,
            R_cw=pose.R_cw.copy(),
            t_cw=pose.t_cw.copy(),
            track_ids=tracks.track_ids.copy(),
            uv_px=tracks.uv_px.copy(),
            xy_norm=tracks.xy_norm.copy(),
            intensities=tracks.intensities.copy(),
        )
        self._next_kf_id += 1

        # Triangulate unmapped 2D tracks against up to 2 best-baseline covisible keyframes
        mapped = self.map_mgr.mapped_track_ids
        unmapped_mask = np.array(
            [int(tid) not in mapped for tid in new_kf.track_ids.tolist()], dtype=bool
        )
        unmapped_ids = new_kf.track_ids[unmapped_mask]

        if unmapped_ids.shape[0] >= 6:
            c_new = new_kf.camera_center_w
            # Sort existing keyframes descending by shared unmapped tracks * baseline
            scored_refs: list[tuple[float, KeyframeRecord]] = []
            for ref_kf in self.map_mgr.keyframes:
                baseline = float(np.linalg.norm(c_new - ref_kf.camera_center_w))
                if baseline < 1e-3:
                    continue
                shared = np.intersect1d(ref_kf.track_ids, unmapped_ids, assume_unique=True)
                if shared.shape[0] >= 6:
                    scored_refs.append((baseline * min(shared.shape[0], 60), ref_kf))

            scored_refs.sort(key=lambda item: item[0], reverse=True)

            for _, ref_kf in scored_refs[:2]:
                # Refresh currently unmapped tracks
                mapped = self.map_mgr.mapped_track_ids
                common_ids, idx_ref, idx_new = np.intersect1d(
                    ref_kf.track_ids,
                    new_kf.track_ids,
                    assume_unique=True,
                    return_indices=True,
                )
                still_unmapped = np.array(
                    [int(tid) not in mapped for tid in common_ids.tolist()], dtype=bool
                )
                if int(np.count_nonzero(still_unmapped)) < 4:
                    continue

                idx_r = idx_ref[still_unmapped]
                idx_n = idx_new[still_unmapped]
                cands = triangulate_two_views(
                    R_cw1=ref_kf.R_cw,
                    t_cw1=ref_kf.t_cw,
                    R_cw2=new_kf.R_cw,
                    t_cw2=new_kf.t_cw,
                    xy_norm1=ref_kf.xy_norm[idx_r].astype(np.float64),
                    xy_norm2=new_kf.xy_norm[idx_n].astype(np.float64),
                    track_ids=common_ids[still_unmapped],
                    intensities=new_kf.intensities[idx_n],
                    intrinsics=self.intrinsics,
                    cfg=self.cfg.triangulation,
                    enforce_depth_bounds=True,
                )
                if cands.count > 0:
                    self.map_mgr.insert_points(cands, confirm_immediately=False)

        cull_idx = find_redundant_keyframe_index(self.map_mgr.keyframes, self.cfg.keyframe)
        self.map_mgr.add_keyframe(new_kf, cull_idx=cull_idx)
        self._ref_kf_inliers = max(1, pose.num_inliers)

        # Sliding-Window Local Bundle Adjustment (every N keyframes)
        if (
            self.cfg.local_ba.enabled
            and (new_kf.kf_id % max(1, self.cfg.local_ba.every_n_keyframes)) == 0
        ):
            t_ba = time.perf_counter()
            slots, act_tids, act_xyz = self.map_mgr.get_active_arrays_for_ba()
            ba_res, updated_xyz = run_sliding_window_ba(
                keyframes=self.map_mgr.keyframes,
                active_track_ids=act_tids,
                active_xyz_w=act_xyz,
                intrinsics=self.intrinsics,
                cfg=self.cfg.local_ba,
            )
            if ba_res.ran:
                self.map_mgr.apply_ba_updates(slots, updated_xyz)
                # Sync current pose with the refined latest keyframe pose
                latest_kf = self.map_mgr.keyframes[-1]
                self.current_pose.R_cw = latest_kf.R_cw.copy()
                self.current_pose.t_cw = latest_kf.t_cw.copy()
            timings.local_ba_ms = (time.perf_counter() - t_ba) * 1000.0

    def _rolling_fps(self) -> float:
        if len(self._fps_timestamps) < 2:
            return 0.0
        dt = self._fps_timestamps[-1] - self._fps_timestamps[0]
        if dt <= 1e-6:
            return 0.0
        return (len(self._fps_timestamps) - 1) / dt

    def _render_debug_jpeg(self, gray: np.ndarray, tracks: FeatureTracks) -> bytes:
        vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        # Draw subtle 8x6 spatial bucketing grid
        cw = self.intrinsics.width / float(self.cfg.frontend.grid_cols)
        ch = self.intrinsics.height / float(self.cfg.frontend.grid_rows)
        for c in range(1, self.cfg.frontend.grid_cols):
            x = int(round(c * cw))
            cv2.line(vis, (x, 0), (x, self.intrinsics.height), (48, 52, 58), 1)
        for r in range(1, self.cfg.frontend.grid_rows):
            y = int(round(r * ch))
            cv2.line(vis, (0, y), (self.intrinsics.width, y), (48, 52, 58), 1)

        inlier_set = set(self.current_pose.inlier_track_ids.tolist())
        mapped_set = self.map_mgr.mapped_track_ids
        uv = tracks.uv_px
        tids = tracks.track_ids.tolist()

        for i, tid in enumerate(tids):
            px = int(round(float(uv[i, 0])))
            py = int(round(float(uv[i, 1])))
            if tid in inlier_set:
                color = (80, 240, 110)  # Green: active 3D PnP inlier
                radius = 3
            elif tid in mapped_set:
                color = (60, 180, 250)  # Orange: probation / mapped point
                radius = 2
            else:
                color = (220, 210, 70)  # Cyan-yellow: 2D KLT candidate track
                radius = 2
            cv2.circle(vis, (px, py), radius, color, -1, lineType=cv2.LINE_AA)

        ok, buf = cv2.imencode(
            ".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), self.cfg.viz.jpeg_quality]
        )
        return buf.tobytes() if ok else b""

    def _build_snapshot(
        self, packet: FramePacket, tracks: FeatureTracks, timings: StageTimingsMs
    ) -> TelemetrySnapshot:
        vox_xyz, vox_lum = self.map_mgr.voxel_map.export_cloud()
        kf_centers = (
            np.vstack([kf.camera_center_w for kf in self.map_mgr.keyframes]).astype(np.float32)
            if self.map_mgr.keyframes
            else np.empty((0, 3), dtype=np.float32)
        )
        jpeg = self._render_debug_jpeg(packet.gray, tracks) if self._encode_jpeg else b""

        return TelemetrySnapshot(
            frame_id=packet.frame_id,
            timestamp_ns=packet.timestamp_ns,
            state=self.state.name,
            is_calibrated=self.intrinsics.is_calibrated,
            fps=self._rolling_fps(),
            ram_mb=_current_rss_mb(),
            timings=timings,
            num_tracks=tracks.count,
            num_inliers=self.current_pose.num_inliers,
            num_active_points=self.map_mgr.num_active_points,
            num_voxels=self.map_mgr.voxel_map.size,
            num_keyframes=len(self.map_mgr.keyframes),
            camera_center_w=self.current_pose.camera_center_w.astype(np.float32),
            R_wc=self.current_pose.R_wc.astype(np.float32),
            trajectory_w=self.map_mgr.get_trajectory(),
            keyframe_centers_w=kf_centers,
            map_points_w=vox_xyz,
            map_intensities=vox_lum,
            preview_jpeg=jpeg,
        )
