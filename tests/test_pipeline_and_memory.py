"""Integration tests for M1..M6: end-to-end 3D reconstruction accuracy on SyntheticRoomStream,
strict O(1) bounded memory invariants, and decoupled WebGL HTTP bridge.
"""

from __future__ import annotations

import json
import urllib.request
import numpy as np

from mono3d.acquisition.camera_stream import SyntheticRoomStream
from mono3d.config import MemoryConfig, PipelineConfig
from mono3d.contracts import CandidatePoints3D, KeyframeRecord, TrackingState
from mono3d.mapping.bounded_map import BoundedMapManager
from mono3d.pipeline.vo_engine import MonocularVOEngine
from mono3d.viz.snapshot_slot import DropOldestSnapshotSlot
from mono3d.viz.web_server import WebGLViewerServer


def _umeyama_sim3_ate_rmse(est_xyz: np.ndarray, gt_xyz: np.ndarray) -> float:
    """Compute Sim(3) (7-DoF scale + rotation + translation) aligned ATE RMSE."""
    mu_e = est_xyz.mean(axis=0)
    mu_g = gt_xyz.mean(axis=0)
    X = est_xyz - mu_e
    Y = gt_xyz - mu_g
    var_x = float(np.mean(np.sum(X**2, axis=1)))
    cov = (Y.T @ X) / float(est_xyz.shape[0])
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    scale = float(np.trace(np.diag(D) @ S)) / max(var_x, 1e-12)
    t = mu_g - scale * (R @ mu_e)
    aligned = scale * (est_xyz @ R.T) + t
    errors = np.linalg.norm(aligned - gt_xyz, axis=1)
    return float(np.sqrt(np.mean(errors**2)))


def test_strict_bounded_memory_caps() -> None:
    mem_cfg = MemoryConfig(
        max_keyframes=5,
        max_active_points=64,
        max_voxels=128,
        voxel_size=0.05,
        max_trajectory_history=40,
    )
    mgr = BoundedMapManager(mem_cfg)
    rng = np.random.default_rng(11)

    for step in range(80):
        mgr.append_trajectory_point(np.array([step * 0.1, 0.0, 0.0]))
        kf = KeyframeRecord(
            kf_id=step,
            frame_id=step * 5,
            R_cw=np.eye(3),
            t_cw=np.zeros(3),
            track_ids=np.arange(step * 10, step * 10 + 10, dtype=np.int32),
            uv_px=np.zeros((10, 2), dtype=np.float32),
            xy_norm=np.zeros((10, 2), dtype=np.float32),
            intensities=np.full(10, 128, dtype=np.uint8),
        )
        mgr.add_keyframe(kf)

        cands = CandidatePoints3D(
            xyz_w=rng.uniform(-10.0, 10.0, (20, 3)).astype(np.float32),
            track_ids=np.arange(step * 25 + 1, step * 25 + 21, dtype=np.int32),
            intensities=np.full(20, 180, dtype=np.uint8),
            parallax_deg=np.full(20, 4.0, dtype=np.float32),
            reproj_err_px=np.full(20, 0.5, dtype=np.float32),
        )
        mgr.insert_points(cands, confirm_immediately=True)

        assert len(mgr.keyframes) <= 5
        assert mgr.num_active_points <= 64
        assert mgr.voxel_map.size <= 128
        assert mgr.get_trajectory().shape[0] <= 40


def test_end_to_end_pipeline_and_webgl_server() -> None:
    cfg = PipelineConfig()
    stream = SyntheticRoomStream(width=640, height=480, max_frames=120)
    slot = DropOldestSnapshotSlot()
    server = WebGLViewerServer(slot, host="127.0.0.1", port=18765)
    server.start()

    try:
        engine = MonocularVOEngine(
            intrinsics=stream.intrinsics,
            cfg=cfg,
            telemetry_sink=slot.publish,
            encode_preview_jpeg=True,
        )

        est_centers: list[np.ndarray] = []
        gt_centers: list[np.ndarray] = []

        while True:
            pkt = stream.read()
            if pkt is None:
                break
            pose = engine.process_frame(pkt)
            if pose.state == TrackingState.TRACKING:
                est_centers.append(pose.camera_center_w.copy())
                R_gt, t_gt = stream.ground_truth_pose(pkt.frame_id)
                gt_centers.append(-(R_gt.T @ t_gt))

        assert engine.state == TrackingState.TRACKING
        assert len(est_centers) >= 75
        assert engine.map_mgr.voxel_map.size >= 80

        ate_rmse = _umeyama_sim3_ate_rmse(np.vstack(est_centers), np.vstack(gt_centers))
        # Across ~1.5 meters of 3D room motion, Sim(3)-aligned ATE RMSE must be < 8 cm!
        assert ate_rmse < 0.08, f"Expected Sim(3) ATE RMSE < 0.08 m, got {ate_rmse:.4f} m"

        # Verify decoupled WebGL HTTP endpoints
        with urllib.request.urlopen("http://127.0.0.1:18765/", timeout=2.0) as r_html:
            html = r_html.read().decode("utf-8")
            assert "glCanvas" in html

        with urllib.request.urlopen("http://127.0.0.1:18765/api/snapshot", timeout=2.0) as r_json:
            snap_data = json.loads(r_json.read().decode("utf-8"))
            assert snap_data["state"] == "TRACKING"
            assert snap_data["counts"]["voxels"] >= 80

        with urllib.request.urlopen("http://127.0.0.1:18765/api/frame.jpg", timeout=2.0) as r_jpg:
            jpg_bytes = r_jpg.read()
            assert jpg_bytes[:2] == b"\xff\xd8"
    finally:
        stream.close()
        server.stop()
