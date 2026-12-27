"""CLI runner for real-time monocular 3D reconstruction (PC webcam, video, or synthetic 3D)."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import signal
import time

from mono3d.acquisition.calibration import load_or_estimate_intrinsics
from mono3d.acquisition.camera_stream import (
    FrameSource,
    SyntheticRoomStream,
    VideoFileStream,
    WebcamStream,
)
from mono3d.config import PipelineConfig
from mono3d.pipeline.vo_engine import MonocularVOEngine
from mono3d.viz.snapshot_slot import DropOldestSnapshotSlot
from mono3d.viz.web_server import WebGLViewerServer


def build_parser() -> argparse.ArgumentParser:
    repo_root = Path(__file__).resolve().parents[2]
    default_cfg = repo_root / "configs" / "default_arm_profile.yaml"

    parser = argparse.ArgumentParser(
        description="Real-time 100% geometric monocular 3D reconstruction & visual odometry."
    )
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Input video source: '0' (PC webcam index), 'synthetic', or path to video/image folder.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(default_cfg),
        help="Path to pipeline YAML configuration.",
    )
    parser.add_argument(
        "--intrinsics",
        type=str,
        default=None,
        help="Optional camera_intrinsics.yaml path (auto-estimates pinhole HFOV if omitted/missing).",
    )
    parser.add_argument("--port", type=int, default=None, help="Override WebGL viewer HTTP port.")
    parser.add_argument("--no-viz", action="store_true", help="Disable WebGL HTTP viewer server.")
    parser.add_argument("--max-frames", type=int, default=None, help="Stop after N frames.")
    parser.add_argument("--loop", action="store_true", help="Loop video or synthetic stream continuously.")
    return parser


def open_source(source_arg: str, cfg: PipelineConfig, loop: bool) -> FrameSource:
    if source_arg.lower() == "synthetic":
        return SyntheticRoomStream(
            width=cfg.camera.width,
            height=cfg.camera.height,
            max_frames=600 if loop else None,
            loop=loop,
            fps_pace=float(cfg.camera.target_fps),
        )
    if source_arg.isdigit():
        return WebcamStream(
            device_index=int(source_arg),
            width=cfg.camera.width,
            height=cfg.camera.height,
            target_fps=cfg.camera.target_fps,
        )
    return VideoFileStream(
        source_path=source_arg,
        width=cfg.camera.width,
        height=cfg.camera.height,
        loop=loop,
    )


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    args = build_parser().parse_args(argv)
    cfg = (
        PipelineConfig.from_yaml(args.config)
        if Path(args.config).is_file()
        else PipelineConfig()
    )
    if args.port is not None:
        cfg.viz.port = args.port
    if args.no_viz:
        cfg.viz.enabled = False

    intr_path = args.intrinsics or cfg.camera.intrinsics_path
    intrinsics = load_or_estimate_intrinsics(
        intrinsics_path=intr_path,
        width=cfg.camera.width,
        height=cfg.camera.height,
        assumed_hfov_deg=cfg.camera.assumed_hfov_deg,
    )

    stream = open_source(args.source, cfg, loop=args.loop)
    slot = DropOldestSnapshotSlot() if cfg.viz.enabled else None
    server: WebGLViewerServer | None = None

    if slot is not None:
        server = WebGLViewerServer(slot, host=cfg.viz.host, port=cfg.viz.port)
        server.start()
        logging.info(
            "Decoupled WebGL 3D Viewer active on http://localhost:%d (source=%s)",
            cfg.viz.port,
            args.source,
        )

    engine = MonocularVOEngine(
        intrinsics=intrinsics,
        cfg=cfg,
        telemetry_sink=slot.publish if slot is not None else None,
        encode_preview_jpeg=slot is not None,
    )

    stop_requested = False

    def _handle_sig(_sig: int, _frame: object) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    processed = 0
    try:
        while not stop_requested:
            if args.max_frames is not None and processed >= args.max_frames:
                break
            if slot is not None and slot.consume_reset_request():
                logging.info("Map reset requested from WebGL UI.")
                engine.reset()

            t0 = time.perf_counter()
            pkt = stream.read()
            acq_ms = (time.perf_counter() - t0) * 1000.0
            if pkt is None:
                break

            pose = engine.process_frame(pkt, acquisition_ms=acq_ms)
            processed += 1

            if processed % 60 == 0:
                logging.info(
                    "Frame %4d | State=%-12s | Inliers=%3d | Voxels=%5d | KFs=%2d",
                    pkt.frame_id,
                    pose.state.name,
                    pose.num_inliers,
                    engine.map_mgr.voxel_map.size,
                    len(engine.map_mgr.keyframes),
                )
    finally:
        stream.close()
        if server is not None:
            server.stop()

    logging.info("Stopped cleanly after %d frames.", processed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
