#!/usr/bin/env python3
"""Real-time performance & memory benchmark for Mono3D-VO (PC Webcam or Synthetic 3D Room).

Usage:
  # Auto-detects PC webcam 0 if attached, otherwise runs 600-frame synthetic 3D room benchmark:
  python benchmarks/run_benchmark.py

  # Explicitly benchmark your PC webcam over 450 frames (~15 seconds @ 30 FPS):
  python benchmarks/run_benchmark.py --source 0 --frames 450
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from mono3d.acquisition.calibration import load_or_estimate_intrinsics  # noqa: E402
from mono3d.acquisition.camera_stream import (  # noqa: E402
    FrameSource,
    SyntheticRoomStream,
    VideoFileStream,
    WebcamStream,
)
from mono3d.config import PipelineConfig  # noqa: E402
from mono3d.contracts import TelemetrySnapshot, TrackingState  # noqa: E402
from mono3d.pipeline.vo_engine import MonocularVOEngine  # noqa: E402


def _umeyama_sim3_ate_rmse(est_xyz: np.ndarray, gt_xyz: np.ndarray) -> float:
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
    return float(np.sqrt(np.mean(np.sum((aligned - gt_xyz) ** 2, axis=1))))


def _open_benchmark_source(
    source_arg: str, cfg: PipelineConfig, n_frames: int
) -> tuple[FrameSource, str]:
    if source_arg == "auto":
        try:
            cam = WebcamStream(0, cfg.camera.width, cfg.camera.height, cfg.camera.target_fps)
            return cam, "webcam:0"
        except RuntimeError:
            syn = SyntheticRoomStream(
                width=cfg.camera.width,
                height=cfg.camera.height,
                max_frames=n_frames,
                loop=True,
                fps_pace=None,
            )
            return syn, "synthetic_3d_hall"
    if source_arg == "synthetic":
        return (
            SyntheticRoomStream(
                width=cfg.camera.width,
                height=cfg.camera.height,
                max_frames=n_frames,
                loop=True,
                fps_pace=None,
            ),
            "synthetic_3d_hall",
        )
    if source_arg.isdigit():
        idx = int(source_arg)
        return (
            WebcamStream(idx, cfg.camera.width, cfg.camera.height, cfg.camera.target_fps),
            f"webcam:{idx}",
        )
    return (
        VideoFileStream(source_arg, cfg.camera.width, cfg.camera.height, loop=True),
        f"video:{source_arg}",
    )


def _percentiles(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0}
    arr = np.array(vals, dtype=np.float64)
    return {
        "mean_ms": round(float(np.mean(arr)), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark Mono3D-VO latency, FPS, ATE & RAM.")
    parser.add_argument(
        "--source",
        type=str,
        default="auto",
        help="'auto' (PC webcam 0 if connected, else synthetic), '0', 'synthetic', or video path.",
    )
    parser.add_argument("--frames", type=int, default=600, help="Number of frames to benchmark.")
    parser.add_argument(
        "--config",
        type=str,
        default=str(REPO_ROOT / "configs" / "default_arm_profile.yaml"),
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(REPO_ROOT / "results" / "benchmark_report.json"),
    )
    args = parser.parse_args()

    cfg = PipelineConfig.from_yaml(args.config)
    stream, resolved_name = _open_benchmark_source(args.source, cfg, args.frames)
    intrinsics = load_or_estimate_intrinsics(
        cfg.camera.intrinsics_path,
        width=cfg.camera.width,
        height=cfg.camera.height,
        assumed_hfov_deg=cfg.camera.assumed_hfov_deg,
    )

    fe_ms: list[float] = []
    pose_ms: list[float] = []
    map_ms: list[float] = []
    ba_runs_ms: list[float] = []
    compute_total_ms: list[float] = []
    ram_samples: list[float] = []

    est_centers: list[np.ndarray] = []
    gt_centers: list[np.ndarray] = []

    def _collect(snap: TelemetrySnapshot) -> None:
        fe_ms.append(snap.timings.frontend_ms)
        pose_ms.append(snap.timings.pose_ms)
        map_ms.append(max(0.0, snap.timings.mapping_ms))
        if snap.timings.local_ba_ms > 0.0:
            ba_runs_ms.append(snap.timings.local_ba_ms)
        compute_only = (
            snap.timings.frontend_ms
            + snap.timings.pose_ms
            + max(0.0, snap.timings.mapping_ms)
            + snap.timings.local_ba_ms
        )
        compute_total_ms.append(compute_only)
        ram_samples.append(snap.ram_mb)

    engine = MonocularVOEngine(
        intrinsics=intrinsics,
        cfg=cfg,
        telemetry_sink=_collect,
        encode_preview_jpeg=False,
    )

    print(f"[Benchmark] Source: {resolved_name} | Resolution: {cfg.camera.width}x{cfg.camera.height}")
    print(f"[Benchmark] Calibrated YAML present: {intrinsics.is_calibrated} | Local BA: {cfg.local_ba.enabled}")

    t_wall_0 = time.perf_counter()
    count = 0
    try:
        while count < args.frames:
            t0 = time.perf_counter()
            pkt = stream.read()
            acq_dt = (time.perf_counter() - t0) * 1000.0
            if pkt is None:
                break
            pose = engine.process_frame(pkt, acquisition_ms=acq_dt)
            if isinstance(stream, SyntheticRoomStream) and pose.state == TrackingState.TRACKING:
                eff_id = pkt.frame_id % args.frames
                R_gt, t_gt = stream.ground_truth_pose(eff_id)
                est_centers.append(pose.camera_center_w.copy())
                gt_centers.append(-(R_gt.T @ t_gt))
            count += 1
    finally:
        stream.close()

    wall_s = time.perf_counter() - t_wall_0
    compute_mean_ms = float(np.mean(compute_total_ms)) if compute_total_ms else 0.0
    max_compute_fps = 1000.0 / max(compute_mean_ms, 1e-6)

    ate_rmse_m: float | None = None
    if len(est_centers) >= 20:
        ate_rmse_m = round(
            _umeyama_sim3_ate_rmse(np.vstack(est_centers), np.vstack(gt_centers)), 4
        )

    # Check memory stability between frame 150 (after warmup) and final frame
    ram_warmup = ram_samples[min(150, len(ram_samples) - 1)] if ram_samples else 0.0
    ram_final = ram_samples[-1] if ram_samples else 0.0
    ram_drift_mb = round(ram_final - ram_warmup, 2)

    report = {
        "source": resolved_name,
        "frames_processed": count,
        "resolution": f"{cfg.camera.width}x{cfg.camera.height}",
        "is_calibrated": intrinsics.is_calibrated,
        "local_ba_enabled": cfg.local_ba.enabled,
        "throughput": {
            "wall_fps": round(count / max(wall_s, 1e-6), 2),
            "pure_vo_compute_fps": round(max_compute_fps, 2),
            "realtime_30fps_budget_met": compute_mean_ms < 33.33,
        },
        "stage_latencies": {
            "frontend_klt_fast": _percentiles(fe_ms),
            "pose_pnp_lm": _percentiles(pose_ms),
            "triangulation_mapping": _percentiles(map_ms),
            "local_ba_when_triggered": _percentiles(ba_runs_ms),
            "local_ba_trigger_count": len(ba_runs_ms),
            "total_vo_compute": _percentiles(compute_total_ms),
        },
        "bounded_memory": {
            "final_active_points": engine.map_mgr.num_active_points,
            "max_active_points_cap": cfg.memory.max_active_points,
            "final_voxels": engine.map_mgr.voxel_map.size,
            "max_voxels_cap": cfg.memory.max_voxels,
            "final_keyframes": len(engine.map_mgr.keyframes),
            "max_keyframes_cap": cfg.memory.max_keyframes,
            "rss_after_warmup_mb": round(ram_warmup, 2),
            "rss_final_mb": round(ram_final, 2),
            "rss_drift_mb": ram_drift_mb,
        },
        "accuracy": {
            "sim3_ate_rmse_m": ate_rmse_m,
            "tracked_frames": len(est_centers),
        },
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== Mono3D-VO Benchmark Summary ===")
    print(f"Frames processed       : {count}")
    print(f"Pure VO Compute Speed  : {report['throughput']['pure_vo_compute_fps']:.1f} FPS "
          f"(mean {report['stage_latencies']['total_vo_compute']['mean_ms']:.2f} ms, "
          f"p95 {report['stage_latencies']['total_vo_compute']['p95_ms']:.2f} ms vs 33.3 ms budget)")
    print(f"  - Frontend FAST+KLT  : p50 {report['stage_latencies']['frontend_klt_fast']['p50_ms']:.2f} ms")
    print(f"  - Pose AP3P+LM       : p50 {report['stage_latencies']['pose_pnp_lm']['p50_ms']:.2f} ms")
    print(f"  - Local BA ({len(ba_runs_ms):2d} runs) : p50 {report['stage_latencies']['local_ba_when_triggered']['p50_ms']:.2f} ms")
    print(f"Bounded 3D Map         : {report['bounded_memory']['final_voxels']} / {cfg.memory.max_voxels} voxels | "
          f"{report['bounded_memory']['final_keyframes']} / {cfg.memory.max_keyframes} KFs | "
          f"RAM drift post-warmup = {ram_drift_mb:+.2f} MiB")
    if ate_rmse_m is not None:
        print(f"Sim(3) Trajectory ATE  : {ate_rmse_m:.4f} m RMSE")
    print(f"Report written to      : {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
