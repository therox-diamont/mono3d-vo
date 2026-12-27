"""Decoupled HTTP server streaming binary-packed Float32 3D point clouds and telemetry
to the self-contained WebGL 3D viewer.
"""

from __future__ import annotations

import base64
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
from typing import Any

from mono3d.contracts import TelemetrySnapshot
from mono3d.viz.snapshot_slot import DropOldestSnapshotSlot

_STATIC_DIR = Path(__file__).resolve().parent / "static"


def serialize_snapshot_payload(snap: TelemetrySnapshot) -> bytes:
    """Pack 3D arrays as base64 raw little-endian Float32/Uint8 buffers (<0.2 ms overhead)."""
    pts_b64 = base64.b64encode(snap.map_points_w.astype("<f4", copy=False).tobytes()).decode("ascii")
    lum_b64 = base64.b64encode(snap.map_intensities.astype("u1", copy=False).tobytes()).decode("ascii")
    traj_b64 = base64.b64encode(snap.trajectory_w.astype("<f4", copy=False).tobytes()).decode("ascii")
    kf_b64 = base64.b64encode(snap.keyframe_centers_w.astype("<f4", copy=False).tobytes()).decode("ascii")

    payload: dict[str, Any] = {
        "frame_id": snap.frame_id,
        "state": snap.state,
        "is_calibrated": snap.is_calibrated,
        "fps": round(snap.fps, 1),
        "ram_mb": round(snap.ram_mb, 1),
        "timings": {
            "acq": round(snap.timings.acquisition_ms, 2),
            "fe": round(snap.timings.frontend_ms, 2),
            "pose": round(snap.timings.pose_ms, 2),
            "map": round(snap.timings.mapping_ms, 2),
            "ba": round(snap.timings.local_ba_ms, 2),
            "total": round(snap.timings.total_ms, 2),
        },
        "counts": {
            "tracks": snap.num_tracks,
            "inliers": snap.num_inliers,
            "active_pts": snap.num_active_points,
            "voxels": snap.num_voxels,
            "keyframes": snap.num_keyframes,
        },
        "camera": {
            "center": snap.camera_center_w.tolist(),
            "R_wc": snap.R_wc.reshape(-1).tolist(),
        },
        "buffers": {
            "points_f32": pts_b64,
            "lum_u8": lum_b64,
            "traj_f32": traj_b64,
            "kf_f32": kf_b64,
        },
        "has_jpeg": len(snap.preview_jpeg) > 0,
    }
    return json.dumps(payload, separators=(",", ":")).encode("utf-8")


class WebGLViewerServer:
    """Background daemon HTTP server exposing the WebGL 3D dashboard."""

    def __init__(
        self, slot: DropOldestSnapshotSlot, host: str = "0.0.0.0", port: int = 8765
    ) -> None:
        self.slot = slot
        self.host = host
        self.port = port
        self._index_bytes = (_STATIC_DIR / "index.html").read_bytes()
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        slot = self.slot
        index_bytes = self._index_bytes

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return  # Suppress per-poll stdout noise for real-time performance

            def do_GET(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                if path in ("/", "/index.html"):
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(index_bytes)))
                    self.end_headers()
                    self.wfile.write(index_bytes)
                    return

                if path == "/api/snapshot":
                    snap = slot.latest()
                    if snap is None:
                        body = b'{"ready":false}'
                    else:
                        body = serialize_snapshot_payload(snap)
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                if path == "/api/frame.jpg":
                    snap = slot.latest()
                    jpg = snap.preview_jpeg if snap is not None else b""
                    if not jpg:
                        self.send_response(HTTPStatus.NO_CONTENT)
                        self.end_headers()
                        return
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(jpg)))
                    self.end_headers()
                    self.wfile.write(jpg)
                    return

                self.send_response(HTTPStatus.NOT_FOUND)
                self.end_headers()

            def do_POST(self) -> None:  # noqa: N802
                if self.path.startswith("/api/reset"):
                    slot.request_reset()
                    body = b'{"ok":true}'
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(HTTPStatus.NOT_FOUND)
                self.end_headers()

        ThreadingHTTPServer.allow_reuse_address = True
        self._httpd = ThreadingHTTPServer((self.host, self.port), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=0.5)
