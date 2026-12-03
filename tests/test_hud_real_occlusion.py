from __future__ import annotations

import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from app.vision.hud_body_detector import search_hud_bodies
from tools.hud_lab.detector import DetectorConfig
from tools.hud_lab.occlusion import (
    apply_occlusion,
    build_occlusion_cases,
)
from tools.hud_lab.real_occlusion import decode_png
from tools.hud_lab.render_hp_es import RendererConfig
from tools.hud_lab.body_search import search_hud_by_bodies


ROOT = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "hud_reference"


def load_rgb(path: Path) -> np.ndarray:
    rgba, _info = decode_png(path)
    return rgba[:, :, :3].copy()


def find_baseline(path: Path):
    image = load_rgb(path)
    result = search_hud_by_bodies(image)
    if not result.detected or result.candidate is None:
        raise AssertionError(f"Body-only baseline failed for {path.name}: {result.message}")
    return image, result.candidate


def translated_cases(candidate, hp_pixels, es_pixels, mana_pixels, renderer):
    cases = build_occlusion_cases(
        hp_pixels / renderer.body_width * 100.0,
        es_pixels / renderer.body_width * 100.0,
        mana_pixels / renderer.body_width * 100.0,
        renderer,
    )
    offset = (
        candidate.hud_x - renderer.side_left_x,
        candidate.hud_y - renderer.top_y,
    )
    translated = [
        replace(case, x=case.x + offset[0], y=case.y + offset[1])
        for case in cases
    ]
    return translated, offset


class OriginalPngDecodeTests(unittest.TestCase):
    def test_decodes_all_original_reference_crops(self):
        paths = sorted(ROOT.glob("*.png"))
        self.assertEqual(len(paths), 12)

        expected_sizes = {
            "Снимок экрана 2026-12-01 125659.png": (98, 27),
            "Снимок экрана 2026-12-01 131438.png": (108, 39),
            "Снимок экрана 2026-12-01 132457.png": (98, 28),
            "Снимок экрана 2026-12-01 145129.png": (101, 30),
            "Снимок экрана 2026-12-01 165602.png": (107, 32),
            "Снимок экрана 2026-12-01 174340.png": (104, 34),
            "Снимок экрана 2026-12-02 075230.png": (107, 35),
            "Снимок экрана 2026-12-02 075329.png": (110, 34),
            "Снимок экрана 2026-12-02 075559.png": (108, 33),
            "Снимок экрана 2026-12-02 231944.png": (110, 35),
            "Снимок экрана 2026-12-02 232058.png": (116, 39),
            "Снимок экрана 2026-12-02 232236.png": (113, 37),
        }
        self.assertEqual(len(paths), len(expected_sizes))

        seen_filters: set[int] = set()
        for path in paths:
            with self.subTest(image=path.name):
                image, info = decode_png(path)
                self.assertEqual(
                    (info["width"], info["height"]),
                    expected_sizes[path.name],
                )
                self.assertEqual(info["color_type"], 6)
                self.assertEqual(image.shape, (info["height"], info["width"], 4))
                self.assertEqual(image.dtype.name, "uint8")
                self.assertTrue((image[:, :, 3] == 255).all())
                seen_filters.update(info["filter_counts"])

        self.assertTrue({1, 2, 3}.issubset(seen_filters))


class OriginalHudBaselineTests(unittest.TestCase):
    def test_body_only_detector_recognizes_all_nine_matrix_sources(self):
        expected = {
            "Снимок экрана 2026-12-01 125659.png": (35, 82, 82),
            "Снимок экрана 2026-12-01 131438.png": (82, 41, 82),
            "Снимок экрана 2026-12-01 132457.png": (82, 0, 82),
            "Снимок экрана 2026-12-01 145129.png": (43, 0, 82),
            "Снимок экрана 2026-12-01 165602.png": (82, 0, 45),
            "Снимок экрана 2026-12-01 174340.png": (30, 82, 82),
            "Снимок экрана 2026-12-02 075230.png": (82, 82, 82),
            "Снимок экрана 2026-12-02 075329.png": (82, 82, 82),
            "Снимок экрана 2026-12-02 075559.png": (82, 82, 82),
        }
        self.assertEqual(len(expected), 9)

        for filename, counts in expected.items():
            result = search_hud_by_bodies(load_rgb(ROOT / filename))
            with self.subTest(image=filename):
                self.assertTrue(result.detected, result.message)
                self.assertIsNotNone(result.candidate)
                self.assertEqual(
                    (result.hp_pixels, result.es_pixels, result.mana_pixels),
                    counts,
                )

    def test_three_additional_empty_es_references_are_detected(self):
        expected = {
            "Снимок экрана 2026-12-02 231944.png": ((12, 11), (44, 0, 35)),
            "Снимок экрана 2026-12-02 232058.png": ((14, 13), (44, 0, 41)),
            "Снимок экрана 2026-12-02 232236.png": ((13, 12), (44, 0, 50)),
        }
        for filename, (xy, counts) in expected.items():
            result = search_hud_by_bodies(load_rgb(ROOT / filename))
            with self.subTest(image=filename):
                self.assertTrue(result.detected, result.message)
                self.assertIsNotNone(result.candidate)
                self.assertEqual(
                    (result.candidate.hud_x, result.candidate.hud_y),
                    xy,
                )
                self.assertEqual(
                    (result.hp_pixels, result.es_pixels, result.mana_pixels),
                    counts,
                )


class BodyOnlyMaskBehaviourTests(unittest.TestCase):
    def test_frame_masks_do_not_change_body_only_detection(self):
        path = ROOT / "Снимок экрана 2026-12-01 125659.png"
        image, baseline = find_baseline(path)
        renderer = DetectorConfig().renderer
        cases, offset = translated_cases(
            baseline,
            baseline.hp_pixels,
            baseline.es_pixels,
            baseline.mana_pixels,
            renderer,
        )
        wanted = {
            "hp_es__top_frame__line_5h",
            "hp_es__bottom_frame__line_5h",
            "hp_es__top_left_corner__pixel_1",
            "hp_es__left_side__line_2v",
            "mana__top_frame__line_5h",
            "mana__left_side__line_2v",
        }
        selected = [case for case in cases if case.case_id in wanted]
        self.assertEqual({case.case_id for case in selected}, wanted)
        self.assertTrue(all(case.body_overlap_pixels == 0 for case in selected))

        for case in selected:
            for style in ("magenta", "soft_tint", "palette_confuser"):
                damaged = apply_occlusion(
                    image,
                    case,
                    style=style,
                    renderer_offset=offset,
                )
                result = search_hud_by_bodies(damaged)
                with self.subTest(case=case.case_id, style=style):
                    self.assertTrue(result.detected, result.message)
                    self.assertEqual(
                        (result.candidate.hud_x, result.candidate.hud_y),
                        (baseline.hud_x, baseline.hud_y),
                    )
                    self.assertEqual(
                        (result.hp_pixels, result.es_pixels, result.mana_pixels),
                        (
                            baseline.hp_pixels,
                            baseline.es_pixels,
                            baseline.mana_pixels,
                        ),
                    )

    def test_local_body_occlusion_is_rejected_when_rows_disagree(self):
        path = ROOT / "Снимок экрана 2026-12-01 125659.png"
        image, baseline = find_baseline(path)
        renderer = DetectorConfig().renderer
        cases, offset = translated_cases(
            baseline,
            baseline.hp_pixels,
            baseline.es_pixels,
            baseline.mana_pixels,
            renderer,
        )
        case = next(
            item for item in cases
            if item.case_id == "hp_es__body_interior__pixel_1"
        )
        damaged = apply_occlusion(
            image,
            case,
            style="magenta",
            renderer_offset=offset,
        )

        result = search_hud_by_bodies(damaged)

        self.assertFalse(result.detected)
        self.assertIsNone(result.hp_pixels)


class RealBoundaryAmbiguityTests(unittest.TestCase):
    def test_full_height_boundary_mask_can_look_like_a_real_hp_change(self):
        scenarios = (
            ("Снимок экрана 2026-12-01 131438.png", "dark_brown_flat", 81, 41, 82),
            ("Снимок экрана 2026-12-01 145129.png", "palette_confuser", 44, 0, 82),
        )
        renderer = DetectorConfig().renderer
        for filename, style, expected_hp, expected_es, expected_mana in scenarios:
            image, baseline = find_baseline(ROOT / filename)
            cases, offset = translated_cases(
                baseline,
                baseline.hp_pixels,
                baseline.es_pixels,
                baseline.mana_pixels,
                renderer,
            )
            case = next(
                item for item in cases
                if item.case_id == "hp_es__hp_fill_boundary__line_5v"
            )
            damaged = apply_occlusion(
                image,
                case,
                style=style,
                renderer_offset=offset,
            )
            result = search_hud_by_bodies(damaged)
            with self.subTest(image=filename, style=style):
                self.assertTrue(result.detected, result.message)
                self.assertEqual(
                    (result.hp_pixels, result.es_pixels, result.mana_pixels),
                    (expected_hp, expected_es, expected_mana),
                )


class PaletteConfuserOffsetTests(unittest.TestCase):
    def test_palette_confuser_uses_translated_hp_body_coordinates(self):
        path = ROOT / "Снимок экрана 2026-12-01 131438.png"
        image, baseline = find_baseline(path)
        renderer = DetectorConfig().renderer
        cases, offset = translated_cases(
            baseline,
            baseline.hp_pixels,
            baseline.es_pixels,
            baseline.mana_pixels,
            renderer,
        )
        case = next(
            item for item in cases
            if item.case_id == "hp_es__body_interior__pixel_1"
        )
        damaged = apply_occlusion(
            image,
            case,
            style="palette_confuser",
            renderer_offset=offset,
        )

        canvas_x = case.x - offset[0]
        canvas_y = case.y - offset[1]
        row = canvas_y - renderer.body_y
        source_pixel = image[case.y, case.x, :3].astype(np.int16)
        palette = np.asarray(
            (
                renderer.es_over_hp_rows[row],
                renderer.hp_rows[row],
                renderer.es_over_empty_rows[row],
                renderer.empty_rows[row],
            ),
            dtype=np.int16,
        )
        state = int(np.abs(palette - source_pixel[None, :]).mean(axis=1).argmin())
        expected = palette[(2, 3, 0, 1)[state]].astype(np.uint8)

        self.assertTrue(np.array_equal(damaged[case.y, case.x, :3], expected))
        self.assertNotEqual(canvas_x, -1)

    def test_palette_confuser_uses_translated_mana_body_coordinates(self):
        path = ROOT / "Снимок экрана 2026-12-01 131438.png"
        image, baseline = find_baseline(path)
        renderer = DetectorConfig().renderer
        cases, offset = translated_cases(
            baseline,
            baseline.hp_pixels,
            baseline.es_pixels,
            baseline.mana_pixels,
            renderer,
        )
        case = next(
            item for item in cases
            if item.case_id == "mana__body_interior__pixel_1"
        )
        damaged = apply_occlusion(
            image,
            case,
            style="palette_confuser",
            renderer_offset=offset,
        )

        canvas_y = case.y - offset[1]
        row = canvas_y - (renderer.body_y + renderer.mana_y_offset)
        source_pixel = image[case.y, case.x, :3].astype(np.int16)
        palette = np.asarray(
            (renderer.mana_rows[row], renderer.mana_empty_rows[row]),
            dtype=np.int16,
        )
        state = int(np.abs(palette - source_pixel[None, :]).mean(axis=1).argmin())
        expected = palette[1 - state].astype(np.uint8)

        self.assertTrue(np.array_equal(damaged[case.y, case.x, :3], expected))


if __name__ == "__main__":
    unittest.main()
