from __future__ import annotations

import numpy as np

from app.vision.bar_detector import BarDetector
from tools.hud_lab.occlusion import render_rgb_hud
from tools.hud_lab.render_hp_es import RendererConfig


def make_hud(hp: float, es: float, mana: float) -> np.ndarray:
    return render_rgb_hud(hp, es, mana, RendererConfig())


def place_hud(canvas: np.ndarray, hud: np.ndarray, x: int, y: int) -> None:
    canvas[y:y + hud.shape[0], x:x + hud.shape[1], :] = hud


def test_detector_follows_hud_translation_inside_selected_region():
    hud = make_hud(50.0, 25.0, 75.0)
    canvas = np.full((90, 180, 3), (41, 57, 69), dtype=np.uint8)
    place_hud(canvas, hud, 37, 26)

    result = BarDetector(82).detect(canvas)

    assert result.detected, result.message
    assert result.bar_x == 45
    assert result.hp_y == 37.0
    assert result.mana_y == 45.0


def test_detector_does_not_lock_to_the_previous_hud_position():
    hud = make_hud(61.0, 15.0, 79.0)
    detector = BarDetector(82)

    first_canvas = np.full((90, 180, 3), (17, 29, 43), dtype=np.uint8)
    place_hud(first_canvas, hud, 18, 12)
    first = detector.detect(first_canvas)
    assert first.detected, first.message
    assert first.bar_x == 26

    second_canvas = np.full((90, 180, 3), (17, 29, 43), dtype=np.uint8)
    place_hud(second_canvas, hud, 68, 42)
    second = detector.detect(second_canvas)

    assert second.detected, second.message
    assert second.bar_x == 76
    assert second.hp_y == 53.0


def test_two_complete_huds_in_one_region_are_rejected_as_ambiguous():
    hud = make_hud(100.0, 0.0, 100.0)
    canvas = np.zeros((34, 230, 3), dtype=np.uint8)
    place_hud(canvas, hud, 10, 2)
    place_hud(canvas, hud, 120, 2)

    result = BarDetector(82).detect(canvas)

    assert not result.detected
    assert not result.preserve_triggers
    assert "0.000" in result.message


def test_rejected_frame_never_preserves_old_trigger_arming_state():
    detector = BarDetector(82)
    valid = make_hud(80.0, 20.0, 75.0)
    assert detector.detect(valid).detected

    empty = np.zeros((80, 160, 3), dtype=np.uint8)
    result = detector.detect(empty)

    assert not result.detected
    assert not result.preserve_triggers


def test_reset_is_safe_and_does_not_restore_position_tracking():
    detector = BarDetector(82)
    detector.reset()
    hud = make_hud(55.0, 22.0, 63.0)
    result = detector.detect(hud)

    assert result.detected, result.message
