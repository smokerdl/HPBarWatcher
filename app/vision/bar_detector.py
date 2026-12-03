"""Application adapter for the body-only HP/ES + Mana HUD detector."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.vision.hud_body_detector import (
    HUDSearchConfig,
    BodyOnlyHUDDetector,
    scaled_hud_template,
)


@dataclass(frozen=True)
class ResourceReadout:
    detected: bool
    hp: float = 0.0
    es: float = 0.0
    mana: float = 0.0
    confidence: float = 0.0
    bar_x: int | None = None
    hp_y: float | None = None
    mana_y: float | None = None
    message: str = "\u041f\u0430\u0440\u0430 HP/ES + Mana \u043d\u0435 \u043e\u0431\u043d\u0430\u0440\u0443\u0436\u0435\u043d\u0430"
    # Kept for compatibility with the current UI. The body-only detector has
    # no temporal tracking grace period, so rejected frames always reset
    # trigger arming.
    preserve_triggers: bool = False


class BarDetector:
    """Find the calibrated HUD using only HP/ES and Mana bar bodies.

    bar_width_px remains writable because MainWindow updates it when the
    monitor resolution changes. Only horizontal body geometry is scaled;
    calibrated five-row color profiles and vertical spacing remain fixed.
    """

    CALIBRATION_WIDTH_PX = 82
    MIN_WIDTH_PX = 20
    MAX_WIDTH_PX = 240

    def __init__(self, bar_width_px: int = 82, min_fill_px: int = 1) -> None:
        self.min_fill_px = max(1, int(min_fill_px))
        self._bar_width_px = self.CALIBRATION_WIDTH_PX
        self._detector = BodyOnlyHUDDetector()
        self.bar_width_px = bar_width_px

    @property
    def bar_width_px(self) -> int:
        return self._bar_width_px

    @bar_width_px.setter
    def bar_width_px(self, value: int) -> None:
        width = max(self.MIN_WIDTH_PX, min(self.MAX_WIDTH_PX, int(value)))
        if width == getattr(self, "_bar_width_px", None):
            return
        self._bar_width_px = width
        self._detector = BodyOnlyHUDDetector(
            HUDSearchConfig(renderer=scaled_hud_template(width))
        )

    def reset(self) -> None:
        """Reset is intentionally stateless: there is no last-position lock."""
        return None

    def detect(self, rgb: np.ndarray) -> ResourceReadout:
        result = self._detector.detect(rgb)
        candidate = result.candidate
        if not result.detected or candidate is None:
            return ResourceReadout(False, message=result.message)

        config = self._detector.config
        renderer = config.renderer
        body_width = renderer.body_width
        hp_y = (
            candidate.hud_y
            + (renderer.body_y - renderer.top_y)
            + (renderer.body_height - 1) / 2.0
        )
        mana_y = hp_y + renderer.mana_y_offset
        confidence = max(
            0.0,
            min(1.0, 1.0 - candidate.mean_error / config.max_mean_absolute_error),
        )

        return ResourceReadout(
            detected=True,
            hp=round(candidate.hp_pixels / body_width * 100.0, 1),
            es=round(candidate.es_pixels / body_width * 100.0, 1),
            mana=round(candidate.mana_pixels / body_width * 100.0, 1),
            confidence=round(confidence, 3),
            bar_x=candidate.hud_x,
            hp_y=hp_y,
            mana_y=mana_y,
            message="HUD \u043d\u0430\u0439\u0434\u0435\u043d \u043f\u043e \u0442\u0435\u043b\u0430\u043c HP/ES \u0438 Mana",
        )
