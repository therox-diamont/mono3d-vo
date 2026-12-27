"""Non-blocking drop-oldest (maxsize=1) telemetry slot decoupling VO compute from WebGL."""

from __future__ import annotations

import threading

from mono3d.contracts import TelemetrySnapshot


class DropOldestSnapshotSlot:
    """Single-slot atomic exchange buffer: VO producer never blocks on slow UI consumers."""

    def __init__(self) -> None:
        self._latest: TelemetrySnapshot | None = None
        self._reset_event = threading.Event()

    def publish(self, snapshot: TelemetrySnapshot) -> None:
        """O(1) non-blocking overwrite of latest immutable snapshot."""
        self._latest = snapshot

    def latest(self) -> TelemetrySnapshot | None:
        """O(1) non-blocking read of most recent snapshot."""
        return self._latest

    def request_reset(self) -> None:
        self._reset_event.set()

    def consume_reset_request(self) -> bool:
        if self._reset_event.is_set():
            self._reset_event.clear()
            return True
        return False
