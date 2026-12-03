import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication

from app.ui.key_capture import KeyCaptureButton


@pytest.fixture(scope="module")
def qt_app():
    return QApplication.instance() or QApplication([])


def _key_event(key, modifiers, scan_code, virtual_key=0, native_modifiers=0):
    return QKeyEvent(
        QEvent.Type.KeyPress,
        key,
        modifiers,
        scan_code,
        virtual_key,
        native_modifiers,
        "",
        False,
        1,
    )


@pytest.mark.parametrize(
    ("modifier_key", "scan_code"),
    [
        (Qt.Key.Key_Control, 0x1D),
        (Qt.Key.Key_Shift, 0x2A),
    ],
)
def test_modifier_key_alone_does_not_complete_capture(qt_app, modifier_key, scan_code):
    button = KeyCaptureButton("1")
    button.begin_capture()

    button.keyPressEvent(
        _key_event(modifier_key, Qt.KeyboardModifier.NoModifier, scan_code)
    )

    assert button._capturing
    assert button.key_label == "1"


@pytest.mark.parametrize(
    ("modifier_key", "modifier_flag", "expected"),
    [
        (Qt.Key.Key_Control, Qt.KeyboardModifier.ControlModifier, "Ctrl+Q"),
        (Qt.Key.Key_Shift, Qt.KeyboardModifier.ShiftModifier, "Shift+Q"),
    ],
)
def test_single_modifier_plus_primary_key_is_captured(
    qt_app, modifier_key, modifier_flag, expected
):
    button = KeyCaptureButton("1")
    button.begin_capture()

    button.keyPressEvent(
        _key_event(modifier_key, Qt.KeyboardModifier.NoModifier, 0x1D)
    )
    button.keyPressEvent(
        _key_event(Qt.Key.Key_Q, modifier_flag, 0x10, virtual_key=0x51)
    )

    assert not button._capturing
    assert button.key_label == expected


def test_ctrl_and_shift_together_are_rejected(qt_app):
    button = KeyCaptureButton("1")
    button.begin_capture()

    button.keyPressEvent(
        _key_event(
            Qt.Key.Key_Q,
            Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier,
            0x10,
            virtual_key=0x51,
        )
    )

    assert button._capturing
    assert button.key_label == "1"
    assert "только один модификатор" in button.toolTip().lower()


def test_alt_combination_is_rejected(qt_app):
    button = KeyCaptureButton("1")
    button.begin_capture()

    button.keyPressEvent(
        _key_event(Qt.Key.Key_Q, Qt.KeyboardModifier.AltModifier, 0x10)
    )

    assert button._capturing
    assert button.key_label == "1"


def test_main_window_resource_grid_has_room_for_both_actions(qt_app, monkeypatch):
    from app.config.settings import AppSettings
    from app.ui import main_window as main_window_module
    from app.ui.main_window import MainWindow

    monkeypatch.setattr(main_window_module, "load_settings", lambda: AppSettings())
    monkeypatch.setattr(main_window_module, "save_settings", lambda _settings: None)

    window = MainWindow()
    try:
        window.show()
        qt_app.processEvents()
        settings_box = window.resource_controls["hp"][0].parentWidget()
        grid = settings_box.layout()
        assert grid.columnCount() == 6
        assert grid.rowCount() == 6
        assert settings_box.minimumWidth() >= 690
        assert window.minimumWidth() >= 720
        assert window.minimumHeight() >= 900
        assert settings_box.height() >= grid.sizeHint().height()

        labels = {"hp": "HP", "es": "Энергощит", "mana": "Мана"}
        for resource_index, name in enumerate(("hp", "es", "mana")):
            first_row = resource_index * 2
            (
                enabled, threshold, key_button,
                second_enabled, second_threshold, second_key_button,
            ) = window.resource_controls[name]
            assert grid.itemAtPosition(first_row, 0).widget().text() == labels[name]
            assert grid.itemAtPosition(first_row + 1, 0).widget().text() == labels[name]
            assert grid.itemAtPosition(first_row, 5).widget() is key_button
            assert grid.itemAtPosition(first_row + 1, 5).widget() is second_key_button
            assert enabled.minimumHeight() >= 28
            assert threshold.height() >= 28
            assert key_button.minimumHeight() >= 28
            assert second_enabled.minimumHeight() >= 28
            assert second_threshold.height() >= 28
            assert second_key_button.minimumHeight() >= 28
            assert grid.rowMinimumHeight(first_row) >= 34
            assert grid.rowMinimumHeight(first_row + 1) >= 34
            assert not second_enabled.isChecked()
            assert second_threshold.value() == 15.0
            assert second_key_button.key_label == "F1"

        assert not hasattr(window, "width_spin")
        assert window.interval_spin.value() == 50
    finally:
        window._stop()
        window.deleteLater()


def test_main_window_queues_both_same_poll_crossings_in_threshold_order(qt_app, monkeypatch):
    from app.automation.keyboard_input import KeyBinding
    from app.config.settings import AppSettings
    from app.ui import main_window as main_window_module
    from app.ui.main_window import MainWindow
    from app.vision.bar_detector import ResourceReadout

    monkeypatch.setattr(main_window_module, "load_settings", lambda: AppSettings())
    monkeypatch.setattr(main_window_module, "save_settings", lambda _settings: None)

    class RecordingKeyboard:
        def __init__(self):
            self.queued = None

        def foreground_is_external(self):
            return True

        def tap_sequence(self, bindings, hold_ms):
            self.queued = (tuple(bindings), hold_ms)
            return True

    window = MainWindow()
    original_keyboard = window.keyboard
    fake_keyboard = RecordingKeyboard()
    window.keyboard = fake_keyboard
    try:
        window.auto_actions_check.setChecked(True)
        enabled, first_threshold, first_key, second_enabled, second_threshold, second_key = (
            window.resource_controls["hp"]
        )
        enabled.setChecked(True)
        first_threshold.setValue(50.0)
        second_enabled.setChecked(True)
        second_threshold.setValue(20.0)

        # First sample arms both independent triggers above both thresholds.
        window._process_triggers(
            ResourceReadout(detected=True, hp=60.0, es=100.0, mana=100.0)
        )
        # A single poll then observes both crossings; the upper threshold wins first.
        actions = window._process_triggers(
            ResourceReadout(detected=True, hp=15.0, es=100.0, mana=100.0)
        )

        assert fake_keyboard.queued is not None
        bindings, hold_ms = fake_keyboard.queued
        assert bindings == (
            KeyBinding(first_key.scan_code, first_key.extended, first_key.modifier),
            KeyBinding(second_key.scan_code, second_key.extended, second_key.modifier),
        )
        assert hold_ms == window.hold_duration_spin.value()
        assert any("действие 1 ниже 50%" in action for action in actions)
        assert any("действие 2 ниже 20%" in action for action in actions)
    finally:
        window.keyboard = original_keyboard
        window._stop()
        window.deleteLater()
