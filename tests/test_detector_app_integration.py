from __future__ import annotations

import os

import pytest
import numpy as np

from PySide6.QtWidgets import QApplication

from app.ui.main_window import MainWindow
from app.vision.bar_detector import ResourceReadout
from app.vision.hud_body_detector import BodySearchResult


@pytest.fixture
def main_window(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    yield window
    window.close()
    app.processEvents()


def test_main_window_keeps_current_dual_threshold_controls(main_window):
    assert set(main_window.resource_controls) == {"hp", "es", "mana"}
    assert all(len(controls) == 6 for controls in main_window.resource_controls.values())
    assert not hasattr(main_window, "width_spin")
    assert hasattr(main_window, "_update_effective_bar_width")


def test_rejected_frame_clears_displayed_values_and_disarms_both_thresholds(main_window):
    window = main_window

    # Populate the UI with a previous valid readout.
    window._show_readout(
        ResourceReadout(
            detected=True,
            hp=82.9,
            es=45.1,
            mana=67.0,
            confidence=0.99,
            bar_x=12,
            hp_y=30.0,
            mana_y=38.0,
            message="test valid frame",
        )
    )
    assert window.value_bars["hp"].value() == 829
    assert window.value_labels["hp"].text() == "82.9%"
    assert window.value_labels["mana"].text() == "67.0%"

    # Explicitly arm both independent HP thresholds, then reject the next frame.
    trigger = window.triggers["hp"]
    trigger.update(
        90.0, 70.0, 30.0,
        detected=True, enabled=True, second_enabled=True,
    )
    rejected = ResourceReadout(
        detected=False,
        message="HUD body pair rejected",
        preserve_triggers=False,
    )
    window._show_readout(rejected)

    assert all(window.value_bars[name].value() == 0 for name in ("hp", "es", "mana"))
    assert all(window.value_labels[name].text() == "—" for name in ("hp", "es", "mana"))
    assert window.status_label.text() == rejected.message

    # Neither threshold may fire from the stale armed state.
    assert trigger.update(
        10.0, 70.0, 30.0,
        detected=True, enabled=True, second_enabled=True,
    ) == []


def test_body_search_result_defaults_to_rejected_state():
    result = BodySearchResult()
    assert result.detected is False
    assert "HUD" in result.message


def test_poll_without_hud_is_a_normal_rejection_not_a_capture_error(main_window, monkeypatch):
    window = main_window

    class EmptyScreenCapture:
        def capture(self, _region):
            return np.zeros((115, 204, 3), dtype=np.uint8)

        def close(self):
            pass

    window.capture = EmptyScreenCapture()
    window.settings.region = object()
    monkeypatch.setattr(window, "_update_effective_bar_width", lambda: None)
    monkeypatch.setattr(window, "_show_preview", lambda _frame: None)

    window._poll_screen()

    status = window.status_label.text()
    assert status.startswith("HUD")
    assert all(window.value_bars[name].value() == 0 for name in ("hp", "es", "mana"))
    assert all(not window.value_labels[name].text().endswith("%") for name in ("hp", "es", "mana"))
