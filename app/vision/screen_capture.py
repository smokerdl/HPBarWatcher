"""Small-area desktop capture using MSS."""
from __future__ import annotations

import time

import numpy as np
import mss

from app.config.settings import Region


class ScreenCapture:
    MONITOR_REFRESH_INTERVAL_S = 0.5

    def __init__(self) -> None:
        self._sct = mss.MSS()
        self._monitors = list(self._sct.monitors)
        self._monitor_refresh_at = time.monotonic()

    def _refresh_monitors_if_needed(self) -> None:
        now = time.monotonic()
        if now - self._monitor_refresh_at < self.MONITOR_REFRESH_INTERVAL_S:
            return

        monitor_reader = None
        try:
            # Use a fresh MSS instance because the capture instance's monitor
            # list is cached and does not follow display-mode changes.
            monitor_reader = mss.MSS()
            self._monitors = list(monitor_reader.monitors)
            self._monitor_refresh_at = now
        except Exception:
            # Keep the previous valid monitor list and retry on the next poll.
            pass
        finally:
            if monitor_reader is not None:
                monitor_reader.close()

    def screen_size(self, region: Region) -> tuple[int, int]:
        """Return current physical dimensions of the monitor containing the ROI."""
        self._refresh_monitors_if_needed()
        center_x = region.x + region.width // 2
        center_y = region.y + region.height // 2
        for monitor in self._monitors[1:]:
            if (
                monitor["left"] <= center_x < monitor["left"] + monitor["width"]
                and monitor["top"] <= center_y < monitor["top"] + monitor["height"]
            ):
                return int(monitor["width"]), int(monitor["height"])
        primary = self._monitors[1] if len(self._monitors) > 1 else self._monitors[0]
        return int(primary["width"]), int(primary["height"])

    def capture(self, region: Region) -> np.ndarray:
        monitor = {
            "left": int(region.x),
            "top": int(region.y),
            "width": int(region.width),
            "height": int(region.height),
        }
        shot = self._sct.grab(monitor)
        bgra = np.asarray(shot, dtype=np.uint8)
        return bgra[:, :, :3][:, :, ::-1].copy()

    def close(self) -> None:
        self._sct.close()
