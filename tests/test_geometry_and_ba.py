"""Unit tests for M3 & M4: 2-view bootstrap degeneracy handling, PnP with outliers,
4-stage triangulation filters, and sparse Local Bundle Adjustment with locked 7-DoF gauge.
"""

from __future__ import annotations

import cv2
import numpy as np

from mono3d.config import (
    BootstrapConfig,
    LocalBAConfig,
    TrackingConfig,
    TriangulationConfig,
)
from mono3d.contracts import (
    CameraIntrinsics,
    FeatureTracks,
    KeyframeRecord,
    TrackingState,
)
from mono3d.geometry.initializer import MonocularInitializer
from mono3d.geometry.local_ba import run_sliding_window_ba
from mono3d.geometry.pose_estimator import PnPPoseEstimator
from mono3d.geometry.triangulator import triangulate_two_views


def _project_norm_and_px(
    pts_w: np.ndarray, R_cw: np.ndarray, t_cw: np.ndarray, intr: CameraIntrinsics
) -> tuple[np.ndarray, np.ndarray]:
    pts_c = (pts_w @ R_cw.T) + t_cw
    xy = (pts_c[:, :2] / pts_c[:, 2:3]).astype(np.float32)
    uv = np.column_stack([xy[:, 0] * intr.fx + intr.cx, xy[:, 1] * intr.fy + intr.cy]).astype(
        np.float32
    )
    return xy, uv


def test_initializer_rejects_pure_rotation_and_bootstraps_on_translation() -> None:
    rng = np.random.default_rng(7)
    intr = CameraIntrinsics.from_approximate_fov(640, 480, 62.0)
    pts_w = np.column_stack(
        [
            rng.uniform(-1.6, 1.6, 160),
            rng.uniform(-1.1, 1.1, 160),
            rng.uniform(2.8, 7.5, 160),
        ]
    )
    tids = np.arange(1, 161, dtype=np.int32)
    ages = np.ones(160, dtype=np.uint16)
    lums = np.full(160, 160, dtype=np.uint8)

    init = MonocularInitializer(intr, BootstrapConfig(), TriangulationConfig())

    # Frame 0 at origin
    xy0, uv0 = _project_norm_and_px(pts_w, np.eye(3), np.zeros(3), intr)
    res0 = init.step(0, FeatureTracks(tids, uv0, xy0, ages, lums))
    assert res0 is None and init.has_reference

    # Frame 1: pure camera yaw rotation (0.08 rad -> ~43 px displacement, ZERO parallax!)
    R_rot, _ = cv2.Rodrigues(np.array([0.0, 0.08, 0.0]))
    xy_rot, uv_rot = _project_norm_and_px(pts_w, R_rot, np.zeros(3), intr)
    res_rot = init.step(1, FeatureTracks(tids, uv_rot, xy_rot, ages + 1, lums))
    assert res_rot is None, "Initializer must reject pure rotation without translational parallax!"

    # Frame 2: real lateral baseline translation (t_cw = [-0.45, 0.02, 0.10])
    R_tr, _ = cv2.Rodrigues(np.array([0.01, -0.04, 0.0]))
    t_tr = np.array([-0.45, 0.02, 0.10])
    xy_tr, uv_tr = _project_norm_and_px(pts_w, R_tr, t_tr, intr)
    res_tr = init.step(2, FeatureTracks(tids, uv_tr, xy_tr, ages + 2, lums))

    assert res_tr is not None
    assert res_tr.initial_points.count >= 120
    # Verify canonical scale normalization: median depth Z in KF0 must be 1.0
    med_z = float(np.median(res_tr.initial_points.xyz_w[:, 2]))
    assert np.isclose(med_z, 1.0, atol=0.05)

    # Verify recovered translation direction matches ground truth up to scale
    gt_dir = t_tr / np.linalg.norm(t_tr)
    est_dir = res_tr.kf1.t_cw / np.linalg.norm(res_tr.kf1.t_cw)
    assert float(np.dot(gt_dir, est_dir)) > 0.995


def test_triangulator_rejects_low_parallax_and_reprojection_outliers() -> None:
    intr = CameraIntrinsics.from_approximate_fov(640, 480, 62.0)
    R1 = np.eye(3)
    t1 = np.zeros(3)
    R2 = np.eye(3)
    t2 = np.array([-0.30, 0.0, 0.0])  # 30 cm baseline

    # 10 good points at Z=4m (parallax ~ 4.3 deg), 5 ultra-far points at Z=200m (parallax ~ 0.08 deg)
    good_pts = np.column_stack([np.linspace(-1.0, 1.0, 10), np.zeros(10), np.full(10, 4.0)])
    far_pts = np.column_stack([np.linspace(-5.0, 5.0, 5), np.zeros(5), np.full(5, 200.0)])
    all_pts = np.vstack([good_pts, far_pts])

    xy1, _ = _project_norm_and_px(all_pts, R1, t1, intr)
    xy2, _ = _project_norm_and_px(all_pts, R2, t2, intr)

    # Corrupt 2 good points with large epipolar perpendicular error (15 px)
    xy2[0, 1] += 15.0 / intr.fy
    xy2[1, 1] -= 18.0 / intr.fy

    tids = np.arange(100, 115, dtype=np.int32)
    lums = np.full(15, 200, dtype=np.uint8)
    cands = triangulate_two_views(
        R1, t1, R2, t2, xy1, xy2, tids, lums, intr, TriangulationConfig()
    )
    # Only the 8 clean good-parallax points should survive!
    assert cands.count == 8
    assert set(cands.track_ids.tolist()) == set(range(102, 110))


def test_pnp_estimator_robust_to_25_percent_outliers() -> None:
    rng = np.random.default_rng(99)
    intr = CameraIntrinsics.from_approximate_fov(640, 480, 62.0)
    pts_w = np.column_stack(
        [
            rng.uniform(-1.5, 1.5, 100),
            rng.uniform(-1.0, 1.0, 100),
            rng.uniform(2.0, 6.5, 100),
        ]
    ).astype(np.float32)
    R_gt, _ = cv2.Rodrigues(np.array([0.04, -0.09, 0.03]))
    t_gt = np.array([-0.35, 0.12, -0.25])

    xy, _ = _project_norm_and_px(pts_w.astype(np.float64), R_gt, t_gt, intr)
    # Add 0.15 px Gaussian noise + 25% gross outliers
    xy += (rng.normal(0.0, 0.15, xy.shape) / intr.fx).astype(np.float32)
    xy[:25] += rng.uniform(-0.25, 0.25, (25, 2)).astype(np.float32)

    estimator = PnPPoseEstimator(intr, TrackingConfig())
    pose = estimator.estimate_pose(pts_w, xy, np.arange(100, dtype=np.int32))
    assert pose.state == TrackingState.TRACKING
    assert pose.num_inliers >= 70
    assert np.allclose(pose.t_cw, t_gt, atol=0.015)
    assert np.allclose(pose.R_cw, R_gt, atol=0.005)


def test_local_bundle_adjustment_reduces_error_and_preserves_scale() -> None:
    rng = np.random.default_rng(123)
    intr = CameraIntrinsics.from_approximate_fov(640, 480, 62.0)
    n_pts = 70
    pts_gt = np.column_stack(
        [
            rng.uniform(-1.4, 1.4, n_pts),
            rng.uniform(-0.9, 0.9, n_pts),
            rng.uniform(2.5, 6.0, n_pts),
        ]
    )
    tids = np.arange(1, n_pts + 1, dtype=np.int32)
    lums = np.full(n_pts, 150, dtype=np.uint8)

    gt_poses = [
        (np.eye(3), np.array([0.0, 0.0, 0.0])),
        (cv2.Rodrigues(np.array([0.0, -0.02, 0.0]))[0], np.array([-0.22, 0.0, 0.05])),
        (cv2.Rodrigues(np.array([0.01, -0.04, 0.01]))[0], np.array([-0.45, 0.03, 0.12])),
        (cv2.Rodrigues(np.array([0.02, -0.07, -0.01]))[0], np.array([-0.70, 0.05, 0.20])),
    ]

    keyframes: list[KeyframeRecord] = []
    for k_idx, (R_gt, t_gt) in enumerate(gt_poses):
        xy, uv = _project_norm_and_px(pts_gt, R_gt, t_gt, intr)
        # Perturb poses 2 & 3 (while poses 0 & 1 stay exact anchors locking 7-DoF scale!)
        if k_idx >= 2:
            dR, _ = cv2.Rodrigues(rng.normal(0.0, 0.012, 3))
            R_init = dR @ R_gt
            t_init = t_gt + rng.normal(0.0, 0.035, 3)
        else:
            R_init = R_gt.copy()
            t_init = t_gt.copy()
        keyframes.append(
            KeyframeRecord(
                kf_id=k_idx,
                frame_id=k_idx * 8,
                R_cw=R_init,
                t_cw=t_init,
                track_ids=tids,
                uv_px=uv,
                xy_norm=xy,
                intensities=lums,
            )
        )

    noisy_pts = (pts_gt + rng.normal(0.0, 0.05, pts_gt.shape)).astype(np.float32)
    err_pose_before = np.linalg.norm(keyframes[3].t_cw - gt_poses[3][1])
    err_pts_before = float(np.mean(np.linalg.norm(noisy_pts - pts_gt, axis=1)))

    anchor0_before = keyframes[0].t_cw.copy()
    anchor1_before = keyframes[1].t_cw.copy()

    res, refined_pts = run_sliding_window_ba(
        keyframes=keyframes,
        active_track_ids=tids,
        active_xyz_w=noisy_pts,
        intrinsics=intr,
        cfg=LocalBAConfig(enabled=True, max_opt_keyframes=2, max_iterations=15),
    )

    assert res.ran
    assert res.final_rmse_px < res.initial_rmse_px * 0.25
    # Verify anchor keyframes remained untouched (scale locked!)
    assert np.allclose(keyframes[0].t_cw, anchor0_before)
    assert np.allclose(keyframes[1].t_cw, anchor1_before)

    err_pose_after = np.linalg.norm(keyframes[3].t_cw - gt_poses[3][1])
    err_pts_after = float(np.mean(np.linalg.norm(refined_pts - pts_gt, axis=1)))
    assert err_pose_after < err_pose_before * 0.25
    assert err_pts_after < err_pts_before * 0.35
