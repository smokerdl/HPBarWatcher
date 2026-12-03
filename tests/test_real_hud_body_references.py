from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from app.vision.hud_body_detector import _fit_hp_es_row, _fit_mana_row
from tools.hud_lab.body_search import search_hud_by_bodies
from tools.hud_lab.detector import DetectorConfig
from tools.hud_lab.real_occlusion import decode_png


REFERENCE_CASES = (
    ("231944.png", (12, 11), (44, 0, 35)),
    ("232058.png", (14, 13), (44, 0, 41)),
    ("232236.png", (13, 12), (44, 0, 50)),
)


def load_rgb_png(path: Path) -> np.ndarray:
    rgba, _info = decode_png(path)
    return rgba[:, :, :3].copy()


class RealHudBodyReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.repo_root = Path(__file__).resolve().parents[1]
        cls.reference_dir = cls.repo_root / "tests" / "fixtures" / "hud_reference"
        cls.config = DetectorConfig()

    def resolve_reference(self, suffix: str) -> Path:
        matches = [
            path for path in self.reference_dir.glob("*.png")
            if path.name.endswith(suffix)
        ]
        self.assertEqual(len(matches), 1, f"Expected exactly one reference ending in {suffix}")
        return matches[0]

    def assert_reference_detection(
        self,
        suffix: str,
        expected_hud_xy: tuple[int, int],
        expected_fill_pixels: tuple[int, int, int],
    ) -> None:
        image = load_rgb_png(self.resolve_reference(suffix))
        result = search_hud_by_bodies(image, self.config)

        self.assertTrue(result.detected, result.message)
        self.assertIsNotNone(result.candidate)
        candidate = result.candidate
        assert candidate is not None

        self.assertEqual((candidate.hud_x, candidate.hud_y), expected_hud_xy)
        self.assertEqual(
            (candidate.hp_pixels, candidate.es_pixels, candidate.mana_pixels),
            expected_fill_pixels,
        )
        self.assertGreaterEqual(result.candidate_count, 2)
        self.assertIsNotNone(result.score_margin)
        self.assertGreaterEqual(result.score_margin, 0.10)
        self.assertLessEqual(candidate.mean_error, self.config.max_mean_absolute_error)
        self.assertLessEqual(candidate.max_error, self.config.max_channel_delta)

        renderer = self.config.renderer
        hp_body = image[
            candidate.body_y : candidate.body_y + renderer.body_height,
            candidate.body_x : candidate.body_x + renderer.body_width,
        ].astype(np.int16)
        mana_y = candidate.body_y + renderer.mana_y_offset
        mana_body = image[
            mana_y : mana_y + renderer.body_height,
            candidate.body_x : candidate.body_x + renderer.body_width,
        ].astype(np.int16)

        hp_row_fits = tuple(
            _fit_hp_es_row(hp_body[row], row, renderer)
            for row in range(renderer.body_height)
        )
        mana_row_fits = tuple(
            _fit_mana_row(mana_body[row], row, renderer)
            for row in range(renderer.body_height)
        )
        self.assertEqual(hp_row_fits, (expected_fill_pixels[:2],) * renderer.body_height)
        self.assertEqual(mana_row_fits, (expected_fill_pixels[2],) * renderer.body_height)

    def test_reference_231944_empty_es_partial_hp_and_mana(self) -> None:
        self.assert_reference_detection(*REFERENCE_CASES[0])

    def test_reference_232058_empty_es_partial_hp_and_mana(self) -> None:
        self.assert_reference_detection(*REFERENCE_CASES[1])

    def test_reference_232236_empty_es_partial_hp_and_mana(self) -> None:
        self.assert_reference_detection(*REFERENCE_CASES[2])


if __name__ == "__main__":
    unittest.main()
