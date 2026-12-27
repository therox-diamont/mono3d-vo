"""Unit tests for M1 (calibration, uncalibrated fallback, sparse undistortion) and SoA contracts."""

from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np

from mono3d.acquisition.calibration import (
    calibrate_from_checkerboard_frames,
    load_or_estimate_intrinsics,
    save_intrinsics_yaml,
    undistort_points_sparse,
)
from mono3d.contracts import CameraIntrinsics, FeatureTracks, FramePacket


def test_uncalibrated_fallback_and_yaml_roundtrip(tmp_path: Path) -> None:
    missing_yaml = tmp_path / "nonexistent.yaml"
    est = load_or_estimate_intrinsics(missing_yaml, width=640, height=480, assumed_hfov_deg=62.0)
    assert not est.is_calibrated
    assert est.width == 640 and est.height == 480
    assert 520.0 < est.fx < 550.0
    assert est.cx == 320.0 and est.cy == 240.0
    assert not est.has_distortion

    # Save calibrated YAML with non-zero distortion and reload at half resolution
    cal = CameraIntrinsics(
        width=640,
        height=480,
        K=np.array([[540.0, 0.0, 318.0], [0.0, 542.0, 242.0], [0.0, 0.0, 1.0]]),
        dist_coeffs=np.array([-0.18, 0.04, 0.001, -0.001, 0.0]),
        is_calibrated=True,
    )
    out_yaml = tmp_path / "camera_intrinsics.yaml"
    save_intrinsics_yaml(cal, out_yaml, rms_reproj_err_px=0.28)

    reloaded_half = load_or_estimate_intrinsics(out_yaml, width=320, height=240)
    assert reloaded_half.is_calibrated
    assert reloaded_half.has_distortion
    assert np.isclose(reloaded_half.fx, 270.0)
    assert np.isclose(reloaded_half.cx, 159.0)


def test_sparse_undistort_exact_roundtrip() -> None:
    rng = np.random.default_rng(42)
    pts_3d = np.column_stack(
        [
            rng.uniform(-1.0, 1.0, 80),
            rng.uniform(-0.7, 0.7, 80),
            rng.uniform(2.5, 6.0, 80),
        ]
    ).astype(np.float64)
    expected_xy = (pts_3d[:, :2] / pts_3d[:, 2:3]).astype(np.float32)

    # 1) Zero-distortion affine fast path
    pinhole = CameraIntrinsics.from_approximate_fov(640, 480, hfov_deg=60.0)
    uv_pin = np.column_stack(
        [expected_xy[:, 0] * pinhole.fx + pinhole.cx, expected_xy[:, 1] * pinhole.fy + pinhole.cy]
    ).astype(np.float32)
    xy_pin = undistort_points_sparse(uv_pin, pinhole)
    assert np.allclose(xy_pin, expected_xy, atol=1e-5)

    # 2) Radial-tangential distorted lens path
    distorted = CameraIntrinsics(
        width=640,
        height=480,
        K=pinhole.K.copy(),
        dist_coeffs=np.array([-0.22, 0.065, 0.0015, -0.001, 0.0]),
        is_calibrated=True,
    )
    uv_dist, _ = cv2.projectPoints(
        pts_3d,
        np.zeros(3),
        np.zeros(3),
        distorted.K,
        distorted.dist_coeffs,
    )
    xy_rec = undistort_points_sparse(uv_dist.reshape(-1, 2), distorted)
    assert np.allclose(xy_rec, expected_xy, atol=2e-4)


def test_checkerboard_calibration_from_synthetic_views() -> None:
    cols, rows = 7, 5
    sq = 0.03
    true_K = np.array([[520.0, 0.0, 320.0], [0.0, 520.0, 240.0], [0.0, 0.0, 1.0]])
    true_D = np.array([-0.12, 0.02, 0.0, 0.0, 0.0])

    # Build crisp planar checkerboard texture (9x7 squares -> 7x5 inner corners)
    cell_px = 48
    board_w, board_h = (cols + 1) * cell_px, (rows + 1) * cell_px
    margin = 40
    tex = np.full((board_h + 2 * margin, board_w + 2 * margin), 235, dtype=np.uint8)
    for r in range(rows + 1):
        for c in range(cols + 1):
            if (r + c) % 2 == 0:
                y0 = margin + r * cell_px
                x0 = margin + c * cell_px
                tex[y0 : y0 + cell_px, x0 : x0 + cell_px] = 20

    # 4 outer corners of texture in 3D board plane (Z=0)
    src_2d = np.array(
        [[0, 0], [tex.shape[1] - 1, 0], [tex.shape[1] - 1, tex.shape[0] - 1], [0, tex.shape[0] - 1]],
        dtype=np.float32,
    )
    m_world = (margin / float(cell_px)) * sq
    bw_m = (cols + 1) * sq
    bh_m = (rows + 1) * sq
    corners_3d = np.array(
        [
            [-m_world, -m_world, 0.0],
            [bw_m + m_world, -m_world, 0.0],
            [bw_m + m_world, bh_m + m_world, 0.0],
            [-m_world, bh_m + m_world, 0.0],
        ],
        dtype=np.float64,
    )

    poses = [
        (np.array([0.05, -0.05, 0.0]), np.array([-0.11, -0.08, 0.55])),
        (np.array([0.22, 0.12, 0.08]), np.array([-0.14, -0.06, 0.60])),
        (np.array([-0.20, 0.18, -0.10]), np.array([-0.08, -0.10, 0.58])),
        (np.array([0.15, -0.22, 0.14]), np.array([-0.12, -0.05, 0.62])),
        (np.array([-0.18, -0.16, -0.06]), np.array([-0.10, -0.09, 0.54])),
        (np.array([0.26, 0.04, -0.15]), np.array([-0.09, -0.11, 0.64])),
    ]
    frames: list[np.ndarray] = []
    for rvec, tvec in poses:
        proj, _ = cv2.projectPoints(corners_3d, rvec, tvec, true_K, np.zeros(5))
        H = cv2.getPerspectiveTransform(src_2d, proj.reshape(4, 2).astype(np.float32))
        img = np.full((480, 640), 185, dtype=np.uint8)
        cv2.warpPerspective(tex, H, (640, 480), dst=img, borderMode=cv2.BORDER_TRANSPARENT)
        frames.append(cv2.GaussianBlur(img, (3, 3), 0.5))

    cal, rms, used = calibrate_from_checkerboard_frames(frames, (cols, rows), square_size_m=sq)
    assert used >= 5
    assert rms < 0.8
    assert abs(cal.fx - 520.0) / 520.0 < 0.05


def test_soa_contiguity_invariants() -> None:
    non_contig = np.zeros((480, 1280), dtype=np.uint8)[:, ::2]
    assert not non_contig.flags["C_CONTIGUOUS"]
    pkt = FramePacket(frame_id=1, timestamp_ns=100, gray=non_contig)
    assert pkt.gray.flags["C_CONTIGUOUS"]

    ft = FeatureTracks(
        track_ids=[1, 2, 3],
        uv_px=[[10, 20], [30, 40], [50, 60]],
        xy_norm=[[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]],
        ages=[1, 2, 3],
        intensities=[100, 150, 200],
    )
    assert ft.track_ids.dtype == np.int32 and ft.track_ids.flags["C_CONTIGUOUS"]
    assert ft.uv_px.dtype == np.float32 and ft.uv_px.flags["C_CONTIGUOUS"]
    assert ft.ages.dtype == np.uint16
