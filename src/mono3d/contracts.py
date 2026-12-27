"""Strict Structure-of-Arrays (SoA) data contracts for Python -> C++ ARM portability.

Every cross-module structure wraps C-contiguous NumPy arrays with explicit fixed-width
scalar types (uint8, uint16, int32, float32, float64) so each Python module can be
replaced 1-to-1 by a C++17 / Eigen / NEON implementation without architectural changes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
import math
import numpy as np


class TrackingState(IntEnum):
    """Finite-state machine states of the Visual Odometry engine."""

    WAIT_REF = 0
    INITIALIZING = 1
    TRACKING = 2
    LOST = 3


class PointSlotState(IntEnum):
    """Lifecycle states of a pre-allocated 3D active map slot."""

    EMPTY = 0
    PROBATION = 1
    CONFIRMED = 2


@dataclass(slots=True)
class CameraIntrinsics:
    """Pinhole camera model K and radial-tangential distortion D (Plumb-Bob 5-param)."""

    width: int
    height: int
    K: np.ndarray            # float64[3, 3], C-contiguous
    dist_coeffs: np.ndarray  # float64[5], C-contiguous (k1, k2, p1, p2, k3)
    is_calibrated: bool = False
    assumed_hfov_deg: float = 62.0

    def __post_init__(self) -> None:
        self.K = np.ascontiguousarray(self.K, dtype=np.float64)
        self.dist_coeffs = np.ascontiguousarray(self.dist_coeffs, dtype=np.float64).reshape(-1)
        if self.K.shape != (3, 3):
            raise ValueError(f"Expected K of shape (3, 3), got {self.K.shape}")
        if self.dist_coeffs.size not in (4, 5, 8):
            raise ValueError(f"Expected 4, 5, or 8 distortion coeffs, got {self.dist_coeffs.size}")

    @property
    def fx(self) -> float:
        return float(self.K[0, 0])

    @property
    def fy(self) -> float:
        return float(self.K[1, 1])

    @property
    def cx(self) -> float:
        return float(self.K[0, 2])

    @property
    def cy(self) -> float:
        return float(self.K[1, 2])

    @property
    def mean_focal(self) -> float:
        return 0.5 * (self.fx + self.fy)

    @property
    def has_distortion(self) -> bool:
        return bool(np.any(np.abs(self.dist_coeffs) > 1e-12))

    @classmethod
    def from_approximate_fov(
        cls, width: int, height: int, hfov_deg: float = 62.0
    ) -> "CameraIntrinsics":
        """Construct uncalibrated default pinhole intrinsics from standard webcam HFOV."""
        half_rad = math.radians(max(20.0, min(130.0, hfov_deg)) * 0.5)
        fx = (width * 0.5) / math.tan(half_rad)
        fy = fx
        cx = width * 0.5
        cy = height * 0.5
        K = np.array(
            [
                [fx, 0.0, cx],
                [0.0, fy, cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        dist = np.zeros(5, dtype=np.float64)
        return cls(
            width=width,
            height=height,
            K=K,
            dist_coeffs=dist,
            is_calibrated=False,
            assumed_hfov_deg=hfov_deg,
        )


@dataclass(slots=True)
class FramePacket:
    """Single grayscale frame emitted by M1 (Acquisition)."""

    frame_id: int
    timestamp_ns: int
    gray: np.ndarray  # uint8[H, W], C-contiguous

    def __post_init__(self) -> None:
        if self.gray.ndim != 2 or self.gray.dtype != np.uint8:
            raise ValueError(f"FramePacket.gray must be 2D uint8, got {self.gray.shape} {self.gray.dtype}")
        if not self.gray.flags["C_CONTIGUOUS"]:
            self.gray = np.ascontiguousarray(self.gray)


@dataclass(slots=True)
class FeatureTracks:
    """Structure-of-Arrays (SoA) 2D tracked features emitted by M2 (Frontend)."""

    track_ids: np.ndarray    # int32[N]
    uv_px: np.ndarray        # float32[N, 2] - raw pixel coordinates
    xy_norm: np.ndarray      # float32[N, 2] - undistorted normalized rays (x, y, 1)
    ages: np.ndarray         # uint16[N]
    intensities: np.ndarray  # uint8[N] - sampled pixel luminance for 3D visualization

    def __post_init__(self) -> None:
        self.track_ids = np.ascontiguousarray(self.track_ids, dtype=np.int32)
        self.uv_px = np.ascontiguousarray(self.uv_px, dtype=np.float32).reshape(-1, 2)
        self.xy_norm = np.ascontiguousarray(self.xy_norm, dtype=np.float32).reshape(-1, 2)
        self.ages = np.ascontiguousarray(self.ages, dtype=np.uint16)
        self.intensities = np.ascontiguousarray(self.intensities, dtype=np.uint8)

    @property
    def count(self) -> int:
        return int(self.track_ids.shape[0])

    @classmethod
    def empty(cls) -> "FeatureTracks":
        return cls(
            track_ids=np.empty(0, dtype=np.int32),
            uv_px=np.empty((0, 2), dtype=np.float32),
            xy_norm=np.empty((0, 2), dtype=np.float32),
            ages=np.empty(0, dtype=np.uint16),
            intensities=np.empty(0, dtype=np.uint8),
        )


@dataclass(slots=True)
class PoseEstimate:
    """6-DoF World-to-Camera pose X_c = R_cw * X_w + t_cw emitted by M3."""

    R_cw: np.ndarray         # float64[3, 3]
    t_cw: np.ndarray         # float64[3]
    state: TrackingState
    num_inliers: int = 0
    reproj_rmse_px: float = 0.0
    inlier_track_ids: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))

    def __post_init__(self) -> None:
        self.R_cw = np.ascontiguousarray(self.R_cw, dtype=np.float64).reshape(3, 3)
        self.t_cw = np.ascontiguousarray(self.t_cw, dtype=np.float64).reshape(3)

    @property
    def R_wc(self) -> np.ndarray:
        """Camera-to-World rotation matrix."""
        return self.R_cw.T

    @property
    def camera_center_w(self) -> np.ndarray:
        """Optical center in World coordinates: C_w = -R_cw^T * t_cw."""
        return -(self.R_cw.T @ self.t_cw)

    @classmethod
    def identity(cls, state: TrackingState = TrackingState.WAIT_REF) -> "PoseEstimate":
        return cls(
            R_cw=np.eye(3, dtype=np.float64),
            t_cw=np.zeros(3, dtype=np.float64),
            state=state,
        )


@dataclass(slots=True)
class KeyframeRecord:
    """Compact keyframe entry stored inside the fixed-capacity sliding window."""

    kf_id: int
    frame_id: int
    R_cw: np.ndarray         # float64[3, 3]
    t_cw: np.ndarray         # float64[3]
    track_ids: np.ndarray    # int32[N]
    uv_px: np.ndarray        # float32[N, 2]
    xy_norm: np.ndarray      # float32[N, 2]
    intensities: np.ndarray  # uint8[N]

    @property
    def camera_center_w(self) -> np.ndarray:
        return -(self.R_cw.T @ self.t_cw)


@dataclass(slots=True)
class CandidatePoints3D:
    """Stateless output of M4 (Triangulator)."""

    xyz_w: np.ndarray          # float32[M, 3]
    track_ids: np.ndarray      # int32[M]
    intensities: np.ndarray    # uint8[M]
    parallax_deg: np.ndarray   # float32[M]
    reproj_err_px: np.ndarray  # float32[M]

    @property
    def count(self) -> int:
        return int(self.track_ids.shape[0])

    @classmethod
    def empty(cls) -> "CandidatePoints3D":
        return cls(
            xyz_w=np.empty((0, 3), dtype=np.float32),
            track_ids=np.empty(0, dtype=np.int32),
            intensities=np.empty(0, dtype=np.uint8),
            parallax_deg=np.empty(0, dtype=np.float32),
            reproj_err_px=np.empty(0, dtype=np.float32),
        )


@dataclass(slots=True)
class StageTimingsMs:
    """Per-stage execution times in milliseconds for strict real-time monitoring."""

    acquisition_ms: float = 0.0
    frontend_ms: float = 0.0
    pose_ms: float = 0.0
    mapping_ms: float = 0.0
    local_ba_ms: float = 0.0
    total_ms: float = 0.0


@dataclass(slots=True)
class TelemetrySnapshot:
    """Immutable snapshot sent over a non-blocking drop-oldest slot to M6 (WebGL Viewer)."""

    frame_id: int
    timestamp_ns: int
    state: str
    is_calibrated: bool
    fps: float
    ram_mb: float
    timings: StageTimingsMs
    num_tracks: int
    num_inliers: int
    num_active_points: int
    num_voxels: int
    num_keyframes: int
    camera_center_w: np.ndarray    # float32[3]
    R_wc: np.ndarray               # float32[3, 3]
    trajectory_w: np.ndarray       # float32[T, 3]
    keyframe_centers_w: np.ndarray # float32[K, 3]
    map_points_w: np.ndarray       # float32[M, 3]
    map_intensities: np.ndarray    # uint8[M]
    preview_jpeg: bytes = b""
