from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from app.vision.bar_detector import BarDetector
from app.vision.hud_body_detector import scaled_hud_template
from tools.hud_lab.occlusion import render_rgb_hud
from tools.hud_lab.render_hp_es import RendererConfig


def make_hud(
    hp: float = 72.0,
    es: float = 32.0,
    mana: float = 67.0,
    width: int = 82,
) -> tuple[np.ndarray, RendererConfig]:
    template = scaled_hud_template(width)
    renderer = replace(
        RendererConfig(),
        body_x=template.body_x,
        body_width=template.body_width,
        side_left_x=template.side_left_x,
        side_right_x=template.side_right_x,
    )
    return render_rgb_hud(hp, es, mana, renderer), renderer


@pytest.mark.parametrize(
    ("hp", "es", "mana"),
    [
        (72.0, 0.0, 67.0),
        (100.0, 0.0, 100.0),
        (100.0, 68.0, 100.0),
        (100.0, 100.0, 100.0),
        (100.0, 100.0, 76.0),
        (0.0, 0.0, 0.0),
    ],
)
def test_adapter_converts_detected_body_fills_to_percentages(hp, es, mana):
    image, _renderer = make_hud(hp, es, mana)
    result = BarDetector(82).detect(image)

    assert result.detected, result.message
    assert result.hp == pytest.approx(hp, abs=1.0)
    assert result.es == pytest.approx(es, abs=1.0)
    assert result.mana == pytest.approx(mana, abs=1.0)
    assert result.confidence > 0.0
    assert result.bar_x == 8
    assert result.hp_y == pytest.approx(11.0)
    assert result.mana_y == pytest.approx(19.0)


def test_empty_region_is_not_interpreted_as_zero_resources():
    image = np.zeros((80, 160, 3), dtype=np.uint8)
    result = BarDetector(82).detect(image)

    assert not result.detected
    assert not result.preserve_triggers


def test_a_single_visible_body_is_not_enough_to_confirm_hud():
    image, renderer = make_hud()
    mana_y = renderer.body_y + renderer.mana_y_offset
    image[mana_y:mana_y + renderer.body_height,
          renderer.body_x:renderer.body_x + renderer.body_width] = (0, 0, 0)

    result = BarDetector(82).detect(image)

    assert not result.detected


def test_detector_uses_only_resource_bodies_not_frame_or_background():
    image, renderer = make_hud()
    mask = np.ones(image.shape[:2], dtype=bool)
    mask[
        renderer.body_y:renderer.body_y + renderer.body_height,
        renderer.body_x:renderer.body_x + renderer.body_width,
    ] = False
    mana_y = renderer.body_y + renderer.mana_y_offset
    mask[
        mana_y:mana_y + renderer.body_height,
        renderer.body_x:renderer.body_x + renderer.body_width,
    ] = False
    rng = np.random.default_rng(20261203)
    image[mask] = rng.integers(
        0, 256, size=(int(mask.sum()), 3), dtype=np.uint8
    )

    result = BarDetector(82).detect(image)

    assert result.detected, result.message
    assert result.hp == pytest.approx(72.0, abs=1.0)
    assert result.es == pytest.approx(32.0, abs=1.0)
    assert result.mana == pytest.approx(67.0, abs=1.0)


def test_adapter_scales_full_bar_width_from_82_to_68_pixels():
    detector = BarDetector(82)
    detector.bar_width_px = 68
    image, _renderer = make_hud(72.0, 32.0, 67.0, width=68)

    result = detector.detect(image)

    assert detector.bar_width_px == 68
    assert result.detected, result.message
    assert result.hp == pytest.approx(72.0, abs=1.5)
    assert result.es == pytest.approx(32.0, abs=1.5)
    assert result.mana == pytest.approx(67.0, abs=1.5)
    assert round(result.hp * 68 / 100) == 49
    assert round(result.es * 68 / 100) == 22
    assert round(result.mana * 68 / 100) == 46
