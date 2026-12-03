from app.config.settings import Region
from app.vision import screen_capture


def test_screen_size_refreshes_monitor_dimensions_after_resolution_change(monkeypatch):
    clock = [100.0]
    monitor_state = {
        "monitors": [
            {"left": 0, "top": 0, "width": 1920, "height": 1080},
            {"left": 0, "top": 0, "width": 1920, "height": 1080},
        ]
    }

    class FakeMSS:
        def __init__(self):
            self.monitors = [dict(item) for item in monitor_state["monitors"]]
            self.closed = False

        def close(self):
            self.closed = True

    monkeypatch.setattr(screen_capture.mss, "MSS", FakeMSS)
    monkeypatch.setattr(screen_capture.time, "monotonic", lambda: clock[0])

    capture = screen_capture.ScreenCapture()
    region = Region(100, 100, 120, 60)

    assert capture.screen_size(region) == (1920, 1080)

    monitor_state["monitors"] = [
        {"left": 0, "top": 0, "width": 1600, "height": 900},
        {"left": 0, "top": 0, "width": 1600, "height": 900},
    ]
    clock[0] += screen_capture.ScreenCapture.MONITOR_REFRESH_INTERVAL_S + 0.01

    assert capture.screen_size(region) == (1600, 900)
    capture.close()
