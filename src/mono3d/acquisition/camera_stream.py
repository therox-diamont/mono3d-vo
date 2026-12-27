"""Unified video frame sources:
1. WebcamStream: threaded non-blocking drop-oldest capture for live PC webcams / V4L2.
2. VideoFileStream: deterministic playback from MP4/AVI or image directory.
3. SyntheticRoomStream: 100% geometric 3D textured architectural room rendered via exact
   perspective homographies (<1.5 ms/frame) with known ground-truth 6-DoF poses & 3D geometry.
"""

from __future__ import annotations

import math
from pathlib import Path
import threading
import time
from typing import Protocol
import cv2
import numpy as np

from mono3d.contracts import CameraIntrinsics, FramePacket


class FrameSource(Protocol):
    """Common interface for live webcam, recorded video, and synthetic 3D benchmark streams."""

    width: int
    height: int

    def read(self) -> FramePacket | None: ...
    def close(self) -> None: ...


class WebcamStream:
    """Asynchronous drop-oldest webcam reader preventing USB/OS driver stalls."""

    def __init__(
        self,
        device_index: int = 0,
        width: int = 640,
        height: int = 480,
        target_fps: int = 30,
    ) -> None:
        self._cap = cv2.VideoCapture(device_index)
        if not self._cap.isOpened():
            raise RuntimeError(
                f"Cannot open webcam index {device_index}. "
                "Verify a camera is connected or use '--source synthetic' / '--source video.mp4'."
            )
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._cap.set(cv2.CAP_PROP_FPS, target_fps)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        ok, first = self._cap.read()
        if not ok or first is None:
            self._cap.release()
            raise RuntimeError(f"Webcam {device_index} opened but returned an empty frame.")

        if (first.shape[1], first.shape[0]) != (width, height):
            first = cv2.resize(first, (width, height), interpolation=cv2.INTER_AREA)

        self.width = width
        self.height = height
        self._lock = threading.Lock()
        self._latest_gray: np.ndarray | None = (
            cv2.cvtColor(first, cv2.COLOR_BGR2GRAY) if first.ndim == 3 else first
        )
        self._latest_ts_ns: int = time.monotonic_ns()
        self._latest_seq: int = 0
        self._last_consumed_seq: int = -1
        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()

    def _capture_loop(self) -> None:
        while self._running:
            ok, frame = self._cap.read()
            if not ok or frame is None:
                time.sleep(0.002)
                continue
            ts_ns = time.monotonic_ns()
            if (frame.shape[1], frame.shape[0]) != (self.width, self.height):
                frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
            gray = np.ascontiguousarray(gray, dtype=np.uint8)
            with self._lock:
                self._latest_gray = gray
                self._latest_ts_ns = ts_ns
                self._latest_seq += 1

    def read(self) -> FramePacket | None:
        deadline = time.monotonic() + 1.0
        while self._running and time.monotonic() < deadline:
            with self._lock:
                if self._latest_gray is not None and self._latest_seq != self._last_consumed_seq:
                    self._last_consumed_seq = self._latest_seq
                    return FramePacket(
                        frame_id=self._latest_seq,
                        timestamp_ns=self._latest_ts_ns,
                        gray=self._latest_gray,
                    )
            time.sleep(0.001)
        return None

    def close(self) -> None:
        self._running = False
        if self._thread.is_alive():
            self._thread.join(timeout=0.5)
        self._cap.release()


class VideoFileStream:
    """Sequential reader for recorded video files or sorted image folders."""

    def __init__(
        self,
        source_path: str | Path,
        width: int = 640,
        height: int = 480,
        loop: bool = False,
    ) -> None:
        self._path = Path(source_path)
        self.width = width
        self.height = height
        self._loop = loop
        self._frame_id = 0
        self._image_files: list[Path] = []
        self._cap: cv2.VideoCapture | None = None

        if self._path.is_dir():
            exts = {".png", ".jpg", ".jpeg", ".bmp", ".pgm"}
            self._image_files = sorted(
                p for p in self._path.iterdir() if p.suffix.lower() in exts
            )
            if not self._image_files:
                raise RuntimeError(f"No images found in directory {self._path}")
        else:
            self._cap = cv2.VideoCapture(str(self._path))
            if not self._cap.isOpened():
                raise RuntimeError(f"Failed to open video file {self._path}")

    def read(self) -> FramePacket | None:
        if self._image_files:
            idx = self._frame_id
            if idx >= len(self._image_files):
                if not self._loop:
                    return None
                idx = idx % len(self._image_files)
            img = cv2.imread(str(self._image_files[idx]), cv2.IMREAD_GRAYSCALE)
            if img is None:
                return None
        else:
            assert self._cap is not None
            ok, frame = self._cap.read()
            if not ok or frame is None:
                if not self._loop:
                    return None
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self._cap.read()
                if not ok or frame is None:
                    return None
            img = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame

        if (img.shape[1], img.shape[0]) != (self.width, self.height):
            img = cv2.resize(img, (self.width, self.height), interpolation=cv2.INTER_AREA)

        pkt = FramePacket(
            frame_id=self._frame_id,
            timestamp_ns=time.monotonic_ns(),
            gray=np.ascontiguousarray(img, dtype=np.uint8),
        )
        self._frame_id += 1
        return pkt

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()


class _PlanarQuad3D:
    """3D textured planar surface used by SyntheticRoomStream."""

    __slots__ = ("corners_w", "texture", "tex_src_pts")

    def __init__(self, corners_w: np.ndarray, texture: np.ndarray) -> None:
        self.corners_w = np.asarray(corners_w, dtype=np.float64)  # (4, 3)
        self.texture = np.ascontiguousarray(texture, dtype=np.uint8)
        th, tw = self.texture.shape[:2]
        self.tex_src_pts = np.array(
            [[0, 0], [tw - 1, 0], [tw - 1, th - 1], [0, th - 1]],
            dtype=np.float32,
        )


def _make_architectural_texture(seed: int, size: int = 384, tiles: int = 8) -> np.ndarray:
    """Generate a deterministic multi-scale textured wall/floor patch rich in FAST/KLT corners."""
    rng = np.random.default_rng(seed)
    canvas = np.full((size, size), 115, dtype=np.uint8)
    step = size // tiles

    # Subtle checkerboard base
    for r in range(tiles):
        for c in range(tiles):
            val = 88 if (r + c) % 2 == 0 else 148
            canvas[r * step : (r + 1) * step, c * step : (c + 1) * step] = val

    # Crisp geometric rectangles & fiducial crosses for sharp corners across scales
    for _ in range(42):
        w = int(rng.integers(14, 52))
        h = int(rng.integers(14, 52))
        x = int(rng.integers(8, size - w - 8))
        y = int(rng.integers(8, size - h - 8))
        intensity = int(rng.choice([32, 48, 195, 225]))
        cv2.rectangle(canvas, (x, y), (x + w, y + h), intensity, thickness=-1)
        border_col = 235 if intensity < 120 else 28
        cv2.rectangle(canvas, (x, y), (x + w, y + h), border_col, thickness=2)

    # Slight Gaussian anti-aliasing for sub-pixel KLT gradient accuracy
    canvas = cv2.GaussianBlur(canvas, (3, 3), 0.65)
    return canvas


class SyntheticRoomStream:
    """Fast (<1.5 ms/frame) 3D perspective renderer of a non-planar architectural hall.

    Produces true 640x480 uint8 grayscale frames so real FAST-9 and pyramidal KLT run
    end-to-end without shortcuts, while providing exact ground-truth 6-DoF poses for
    unit tests and ATE trajectory benchmarks.
    """

    def __init__(
        self,
        intrinsics: CameraIntrinsics | None = None,
        width: int = 640,
        height: int = 480,
        max_frames: int | None = 600,
        loop: bool = False,
        fps_pace: float | None = None,
    ) -> None:
        self.width = width
        self.height = height
        self.intrinsics = intrinsics or CameraIntrinsics.from_approximate_fov(
            width=width, height=height, hfov_deg=62.0
        )
        self._max_frames = max_frames
        self._loop = loop
        self._fps_pace = fps_pace
        self._frame_id = 0
        self._last_emit_time = time.monotonic()
        self._quads = self._build_room_geometry()

    def _build_room_geometry(self) -> list[_PlanarQuad3D]:
        """Build a 3D hall (X in [-2.4, 2.4], Y in [-1.4, 1.3], Z in [2.2, 9.5]) + 3D monoliths."""
        quads: list[_PlanarQuad3D] = []
        # Back wall (Z = 9.2)
        quads.append(
            _PlanarQuad3D(
                [[-2.6, -1.5, 9.2], [2.6, -1.5, 9.2], [2.6, 1.4, 9.2], [-2.6, 1.4, 9.2]],
                _make_architectural_texture(101, size=448, tiles=8),
            )
        )
        # Floor (Y = +1.35)
        quads.append(
            _PlanarQuad3D(
                [[-2.6, 1.35, 9.2], [2.6, 1.35, 9.2], [2.6, 1.35, 1.8], [-2.6, 1.35, 1.8]],
                _make_architectural_texture(102, size=448, tiles=10),
            )
        )
        # Ceiling (Y = -1.45)
        quads.append(
            _PlanarQuad3D(
                [[-2.6, -1.45, 1.8], [2.6, -1.45, 1.8], [2.6, -1.45, 9.2], [-2.6, -1.45, 9.2]],
                _make_architectural_texture(103, size=384, tiles=8),
            )
        )
        # Left wall (X = -2.55)
        quads.append(
            _PlanarQuad3D(
                [[-2.55, -1.45, 1.8], [-2.55, -1.45, 9.2], [-2.55, 1.35, 9.2], [-2.55, 1.35, 1.8]],
                _make_architectural_texture(104, size=448, tiles=10),
            )
        )
        # Right wall (X = +2.55)
        quads.append(
            _PlanarQuad3D(
                [[2.55, -1.45, 9.2], [2.55, -1.45, 1.8], [2.55, 1.35, 1.8], [2.55, 1.35, 9.2]],
                _make_architectural_texture(105, size=448, tiles=10),
            )
        )
        # Foreground-left 3D pillar front face (Z = 4.5, X in [-1.35, -0.45])
        quads.append(
            _PlanarQuad3D(
                [[-1.35, -0.7, 4.5], [-0.45, -0.7, 4.5], [-0.45, 1.35, 4.5], [-1.35, 1.35, 4.5]],
                _make_architectural_texture(106, size=256, tiles=6),
            )
        )
        # Midground-right 3D monolith front face (Z = 6.0, X in [0.45, 1.45])
        quads.append(
            _PlanarQuad3D(
                [[0.45, -0.9, 6.0], [1.45, -0.9, 6.0], [1.45, 1.35, 6.0], [0.45, 1.35, 6.0]],
                _make_architectural_texture(107, size=256, tiles=6),
            )
        )
        return quads

    def ground_truth_pose(self, frame_id: int) -> tuple[np.ndarray, np.ndarray]:
        """Return exact World-to-Camera (R_cw, t_cw) at frame_id along a smooth 3D trajectory."""
        t = frame_id / 30.0
        # Smooth lateral + forward + vertical Lissajous camera exploration inside the hall
        cx = 0.65 * math.sin(0.95 * t)
        cy = 0.22 * math.sin(1.45 * t + 0.3)
        cz = 1.45 * (0.5 - 0.5 * math.cos(0.55 * t))  # smoothly explores Z in [0.0, 1.45]
        C_w = np.array([cx, cy, cz], dtype=np.float64)

        yaw = -0.14 * math.sin(0.95 * t)
        pitch = 0.05 * math.cos(1.2 * t)
        roll = 0.03 * math.sin(0.7 * t)

        cy_a, sy_a = math.cos(yaw), math.sin(yaw)
        cp_a, sp_a = math.cos(pitch), math.sin(pitch)
        cr_a, sr_a = math.cos(roll), math.sin(roll)

        R_y = np.array([[cy_a, 0.0, sy_a], [0.0, 1.0, 0.0], [-sy_a, 0.0, cy_a]])
        R_x = np.array([[1.0, 0.0, 0.0], [0.0, cp_a, -sp_a], [0.0, sp_a, cp_a]])
        R_z = np.array([[cr_a, -sr_a, 0.0], [sr_a, cr_a, 0.0], [0.0, 0.0, 1.0]])

        R_wc = R_y @ R_x @ R_z
        R_cw = R_wc.T
        t_cw = -R_cw @ C_w
        return R_cw, t_cw

    def render_frame(self, frame_id: int) -> np.ndarray:
        """Render exact pinhole grayscale projection of the 3D hall at frame_id."""
        R_cw, t_cw = self.ground_truth_pose(frame_id)
        fx, fy = self.intrinsics.fx, self.intrinsics.fy
        cx, cy = self.intrinsics.cx, self.intrinsics.cy

        visible: list[tuple[float, _PlanarQuad3D, np.ndarray]] = []
        for quad in self._quads:
            pts_c = (quad.corners_w @ R_cw.T) + t_cw
            if np.any(pts_c[:, 2] <= 0.25):
                continue
            u = fx * (pts_c[:, 0] / pts_c[:, 2]) + cx
            v = fy * (pts_c[:, 1] / pts_c[:, 2]) + cy
            dst_pts = np.stack([u, v], axis=1).astype(np.float32)
            mean_z = float(np.mean(pts_c[:, 2]))
            visible.append((mean_z, quad, dst_pts))

        # Back-to-front painter's sort
        visible.sort(key=lambda item: item[0], reverse=True)
        canvas = np.full((self.height, self.width), 24, dtype=np.uint8)

        for _, quad, dst_pts in visible:
            H = cv2.getPerspectiveTransform(quad.tex_src_pts, dst_pts)
            cv2.warpPerspective(
                quad.texture,
                H,
                (self.width, self.height),
                dst=canvas,
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_TRANSPARENT,
            )
        return canvas

    def read(self) -> FramePacket | None:
        if not self._loop and self._max_frames is not None and self._frame_id >= self._max_frames:
            return None

        if self._fps_pace is not None and self._fps_pace > 0:
            period = 1.0 / self._fps_pace
            now = time.monotonic()
            rem = period - (now - self._last_emit_time)
            if rem > 0.0005:
                time.sleep(rem)
            self._last_emit_time = time.monotonic()

        eff_id = self._frame_id if not self._loop or not self._max_frames else (self._frame_id % self._max_frames)
        gray = self.render_frame(eff_id)
        pkt = FramePacket(
            frame_id=self._frame_id,
            timestamp_ns=time.monotonic_ns(),
            gray=gray,
        )
        self._frame_id += 1
        return pkt

    def close(self) -> None:
        pass
