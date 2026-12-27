"""Keyframe insertion and redundancy culling rules preventing CPU/RAM saturation."""

from __future__ import annotations

import numpy as np

from mono3d.config import KeyframeConfig
from mono3d.contracts import FeatureTracks, KeyframeRecord, PoseEstimate


def compute_median_ray_parallax_deg(
    kf_ref: KeyframeRecord,
    curr_R_cw: np.ndarray,
    curr_t_cw: np.ndarray,
    curr_tracks: FeatureTracks,
    exclude_mapped_ids: set[int] | None = None,
) -> float:
    """Estimate median bearing-angle change (uncompensated for translation vs depth) or ray angle
    between kf_ref and current pose across shared 2D tracks.
    """
    common_ids, idx_ref, idx_cur = np.intersect1d(
        kf_ref.track_ids,
        curr_tracks.track_ids,
        assume_unique=True,
        return_indices=True,
    )
    if exclude_mapped_ids:
        mask = np.array([int(tid) not in exclude_mapped_ids for tid in common_ids], dtype=bool)
        idx_ref = idx_ref[mask]
        idx_cur = idx_cur[mask]

    if idx_ref.shape[0] < 8:
        return 0.0

    # Rotation-compensated ray angle in world frame: measures pure translational parallax!
    R_wc_ref = kf_ref.R_cw.T
    R_wc_cur = curr_R_cw.T

    n = idx_ref.shape[0]
    ones = np.ones((n, 1), dtype=np.float64)
    rays_ref_c = np.hstack([kf_ref.xy_norm[idx_ref].astype(np.float64), ones])
    rays_cur_c = np.hstack([curr_tracks.xy_norm[idx_cur].astype(np.float64), ones])

    rays_ref_w = rays_ref_c @ R_wc_ref.T
    rays_cur_w = rays_cur_c @ R_wc_cur.T

    rays_ref_w /= np.maximum(np.linalg.norm(rays_ref_w, axis=1, keepdims=True), 1e-12)
    rays_cur_w /= np.maximum(np.linalg.norm(rays_cur_w, axis=1, keepdims=True), 1e-12)

    cos_ang = np.clip(np.sum(rays_ref_w * rays_cur_w, axis=1), -1.0, 1.0)
    ang_deg = np.degrees(np.arccos(cos_ang))
    return float(np.median(ang_deg))


def should_insert_keyframe(
    frame_id: int,
    last_kf: KeyframeRecord,
    ref_kf_inliers: int,
    pose: PoseEstimate,
    tracks: FeatureTracks,
    mapped_track_ids: set[int],
    cfg: KeyframeConfig,
) -> bool:
    """Evaluate multi-criteria keyframe trigger (cooldown + tracking quality + parallax/depletion)."""
    if (frame_id - last_kf.frame_id) < cfg.min_frames_between_kf:
        return False
    if pose.num_inliers < cfg.min_pnp_inliers_for_kf:
        return False

    parallax_unmapped = compute_median_ray_parallax_deg(
        last_kf,
        pose.R_cw,
        pose.t_cw,
        tracks,
        exclude_mapped_ids=mapped_track_ids,
    )
    parallax_all = compute_median_ray_parallax_deg(
        last_kf,
        pose.R_cw,
        pose.t_cw,
        tracks,
        exclude_mapped_ids=None,
    )
    best_parallax = max(parallax_unmapped, parallax_all)

    # Trigger A: Active tracked map points dropped significantly AND minimal baseline exists
    tracked_ratio = float(pose.num_inliers) / float(max(1, ref_kf_inliers))
    if (
        tracked_ratio < cfg.tracked_ratio_drop_trigger
        and best_parallax >= cfg.min_parallax_for_drop_deg
    ):
        return True

    # Trigger B: Strong translational parallax accumulated on unmapped features
    if best_parallax >= cfg.high_parallax_trigger_deg:
        return True

    return False


def find_redundant_keyframe_index(
    keyframes: list[KeyframeRecord],
    cfg: KeyframeConfig,
) -> int | None:
    """Identify an interior keyframe whose tracks are >=90% covered by >=3 other keyframes.

    Never culls the 2 oldest anchor keyframes (scale gauge lock) or the newest keyframe.
    """
    n_kf = len(keyframes)
    if n_kf <= 4:
        return None

    # Count track occurrences across all keyframes in the active sliding window
    track_kf_counts: dict[int, int] = {}
    for kf in keyframes:
        for tid in kf.track_ids.tolist():
            track_kf_counts[tid] = track_kf_counts.get(tid, 0) + 1

    # Check interior keyframes (preserve index 0, 1 as gauge anchors and index n_kf-1 as latest)
    for idx in range(2, n_kf - 1):
        kf = keyframes[idx]
        tids = kf.track_ids.tolist()
        if not tids:
            return idx
        # Track seen in >= 4 total keyframes means >= 3 *other* keyframes observe it
        redundant = sum(1 for tid in tids if track_kf_counts.get(tid, 0) >= 4)
        if (redundant / float(len(tids))) >= cfg.redundancy_cull_ratio:
            return idx
    return None
