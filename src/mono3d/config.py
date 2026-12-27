"""Typed configuration loader aligned with the ARM Profile 1 YAML schema."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import yaml


@dataclass(slots=True)
class CameraConfig:
    width: int = 640
    height: int = 480
    target_fps: int = 30
    assumed_hfov_deg: float = 62.0
    intrinsics_path: str = "configs/camera_intrinsics.yaml"


@dataclass(slots=True)
class FrontendConfig:
    grid_cols: int = 8
    grid_rows: int = 6
    max_tracks: int = 360
    replenish_threshold: int = 270
    min_feature_dist_px: int = 10
    fast_threshold: int = 14
    klt_win_size: int = 15
    klt_max_level: int = 3
    klt_fb_max_err_px: float = 1.0
    border_margin_px: int = 8


@dataclass(slots=True)
class BootstrapConfig:
    min_ref_features: int = 100
    min_tracked_correspondences: int = 70
    min_median_disp_px: float = 22.0
    ransac_thresh_px: float = 1.5
    min_cheirality_ratio: float = 0.85
    min_median_parallax_deg: float = 1.5
    max_reproj_err_px: float = 2.2


@dataclass(slots=True)
class TrackingConfig:
    min_pnp_correspondences: int = 16
    min_valid_inliers: int = 14
    pnp_ransac_thresh_px: float = 2.8
    pnp_max_iterations: int = 100
    max_lost_frames_before_reset: int = 6


@dataclass(slots=True)
class TriangulationConfig:
    min_parallax_deg: float = 1.2
    max_reproj_err_px: float = 2.2
    min_depth: float = 0.08
    max_depth: float = 22.0


@dataclass(slots=True)
class KeyframeConfig:
    min_frames_between_kf: int = 5
    min_pnp_inliers_for_kf: int = 24
    tracked_ratio_drop_trigger: float = 0.68
    min_parallax_for_drop_deg: float = 1.0
    high_parallax_trigger_deg: float = 3.2
    redundancy_cull_ratio: float = 0.90


@dataclass(slots=True)
class LocalBAConfig:
    enabled: bool = True
    every_n_keyframes: int = 2
    max_opt_keyframes: int = 5
    max_iterations: int = 12
    huber_scale_px: float = 1.5


@dataclass(slots=True)
class MemoryConfig:
    max_keyframes: int = 10
    max_active_points: int = 2048
    max_voxels: int = 32768
    voxel_size: float = 0.04
    max_trajectory_history: int = 2048
    probation_min_inliers: int = 3
    probation_max_age: int = 4
    probation_min_ratio: float = 0.50


@dataclass(slots=True)
class VizConfig:
    enabled: bool = True
    host: str = "0.0.0.0"
    port: int = 8765
    jpeg_quality: int = 65


@dataclass(slots=True)
class PipelineConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    frontend: FrontendConfig = field(default_factory=FrontendConfig)
    bootstrap: BootstrapConfig = field(default_factory=BootstrapConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    triangulation: TriangulationConfig = field(default_factory=TriangulationConfig)
    keyframe: KeyframeConfig = field(default_factory=KeyframeConfig)
    local_ba: LocalBAConfig = field(default_factory=LocalBAConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    viz: VizConfig = field(default_factory=VizConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PipelineConfig":
        raw: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls(
            camera=CameraConfig(**raw.get("camera", {})),
            frontend=FrontendConfig(**raw.get("frontend", {})),
            bootstrap=BootstrapConfig(**raw.get("bootstrap", {})),
            tracking=TrackingConfig(**raw.get("tracking", {})),
            triangulation=TriangulationConfig(**raw.get("triangulation", {})),
            keyframe=KeyframeConfig(**raw.get("keyframe", {})),
            local_ba=LocalBAConfig(**raw.get("local_ba", {})),
            memory=MemoryConfig(**raw.get("memory", {})),
            viz=VizConfig(**raw.get("viz", {})),
        )
