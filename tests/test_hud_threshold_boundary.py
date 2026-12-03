"""Characterization tests for one-pixel HP errors near action thresholds.

These tests exercise the existing trigger semantics without changing production
code. The 82-pixel width is the current 1920x1080 reference geometry.
"""
from __future__ import annotations

import unittest

from app.automation.trigger_manager import ThresholdTrigger


BAR_WIDTH = 82


def percent_from_pixels(pixels: int) -> float:
    return round(pixels / BAR_WIDTH * 100.0, 1)


def run_sequence(threshold: float, observed_pixels: list[int]) -> list[bool]:
    trigger = ThresholdTrigger()
    results = [trigger.update(100.0, threshold, detected=True)]
    results.extend(
        trigger.update(percent_from_pixels(pixels), threshold, detected=True)
        for pixels in observed_pixels
    )
    return results


class OnePixelThresholdBoundaryTests(unittest.TestCase):
    def test_one_pixel_underestimate_can_fire_50_percent_action_early(self) -> None:
        # True HP is 41/82 = 50.0%, but a one-pixel underestimate reads 40/82.
        self.assertEqual(percent_from_pixels(41), 50.0)
        self.assertEqual(percent_from_pixels(40), 48.8)
        self.assertEqual(run_sequence(50.0, [40]), [False, True])

    def test_one_pixel_overestimate_can_delay_50_percent_action(self) -> None:
        # True HP is already below 50%, but the erroneous 41px reading keeps
        # the trigger armed; the correct 40px reading fires on the next poll.
        self.assertEqual(run_sequence(50.0, [41, 40]), [False, False, True])

    def test_one_pixel_underestimate_can_fire_30_percent_action_early(self) -> None:
        # 25/82 = 30.5% is above threshold; 24/82 = 29.3% is below it.
        self.assertEqual(percent_from_pixels(25), 30.5)
        self.assertEqual(percent_from_pixels(24), 29.3)
        self.assertEqual(run_sequence(30.0, [24]), [False, True])

    def test_one_pixel_overestimate_can_delay_30_percent_action(self) -> None:
        self.assertEqual(run_sequence(30.0, [25, 24]), [False, False, True])


if __name__ == "__main__":
    unittest.main()
