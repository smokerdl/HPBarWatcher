import unittest

import numpy as np

from tools.hud_lab.occlusion import (
    OCCLUDER_STYLES,
    OcclusionCase,
    apply_occlusion,
    build_occlusion_cases,
    evaluate_occlusion_cases,
    render_rgb_hud,
)
from tools.hud_lab.detector import detect_hud
from tools.hud_lab.render_hp_es import RendererConfig


class OcclusionMatrixTests(unittest.TestCase):
    def test_builds_cases_for_both_bars_and_fill_boundaries(self):
        cases = build_occlusion_cases(72, 32, 67)
        self.assertEqual(len(cases), 208)
        ids = [case.case_id for case in cases]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(any(case.location == "hp_fill_boundary" for case in cases))
        self.assertTrue(any(case.location == "es_fill_boundary" for case in cases))
        self.assertTrue(any(case.location == "mana_fill_boundary" for case in cases))
        self.assertTrue(any(case.location == "bottom_shadow" for case in cases))
        self.assertTrue(any(case.bar == "mana" for case in cases))

    def test_one_pixel_body_mask_has_correct_area_fractions(self):
        cases = build_occlusion_cases(72, 32, 67)
        case = next(
            item for item in cases
            if item.case_id == "hp_es__body_interior__pixel_1"
        )
        self.assertEqual(case.mask_pixels, 1)
        self.assertEqual(case.body_overlap_pixels, 1)
        self.assertAlmostEqual(case.body_overlap_percent, 100 / 410, places=4)
        self.assertAlmostEqual(case.mask_area_as_body_percent, 100 / 410, places=4)
        self.assertAlmostEqual(case.outer_geometry_percent, 100 / (86 * 8), places=4)

    def test_masks_are_inside_each_bars_outer_geometry(self):
        cfg = RendererConfig()
        cases = build_occlusion_cases(72, 32, 67, cfg)
        for case in cases:
            with self.subTest(case=case.case_id):
                self.assertGreaterEqual(case.x, cfg.side_left_x)
                self.assertGreaterEqual(case.y, cfg.top_y)
                self.assertLessEqual(case.x + case.width, cfg.side_right_x + 2)
                self.assertLessEqual(case.y + case.height, 30)

    def test_apply_occlusion_changes_only_requested_rectangle(self):
        image = np.zeros((30, 101, 3), dtype=np.uint8)
        case = OcclusionCase(
            case_id="manual",
            bar="hp_es",
            location="body",
            shape="block",
            x=10,
            y=9,
            width=2,
            height=2,
            mask_pixels=4,
            body_overlap_pixels=4,
            body_overlap_percent=100 * 4 / 410,
            mask_area_as_body_percent=100 * 4 / 410,
            outer_geometry_percent=100 * 4 / (86 * 8),
        )
        result = apply_occlusion(image, case)
        self.assertTrue(np.all(image == 0))
        self.assertTrue(np.all(result[9:11, 10:12] == (255, 0, 255)))
        self.assertEqual(int(np.all(result == (255, 0, 255), axis=2).sum()), 4)

    def test_base_hud_matches_renderer_dimensions(self):
        image = render_rgb_hud(72, 32, 67, RendererConfig())
        self.assertEqual(image.shape, (30, 101, 3))


class OccluderStyleTests(unittest.TestCase):
    def test_all_occluder_styles_are_deterministic_and_record_resource_errors(self):
        image = render_rgb_hud(72, 32, 67, RendererConfig())
        case = next(
            item for item in build_occlusion_cases(72, 32, 67)
            if item.case_id == "hp_es__body_interior__pixel_1"
        )
        for style in OCCLUDER_STYLES:
            first = apply_occlusion(image, case, style=style)
            second = apply_occlusion(image, case, style=style)
            with self.subTest(style=style):
                self.assertTrue(np.array_equal(first, second))
                self.assertFalse(np.array_equal(first, image))

        results = evaluate_occlusion_cases(
            image,
            [case],
            styles=OCCLUDER_STYLES,
            true_hp_percent=72,
            true_es_percent=32,
            true_mana_percent=67,
        )
        self.assertEqual(len(results), len(OCCLUDER_STYLES))
        self.assertEqual({row["occluder_style"] for row in results}, set(OCCLUDER_STYLES))
        for row in results:
            self.assertEqual(row["hp_true_pixels"], 59)
            self.assertEqual(row["es_true_pixels"], 26)
            self.assertEqual(row["mana_true_pixels"], 55)
            for resource in ("hp", "es", "mana"):
                if row["detected"]:
                    self.assertIsNotNone(row[f"{resource}_pixel_error"])
                else:
                    self.assertIsNone(row[f"{resource}_pixel_error"])


class OcclusionThresholdTests(unittest.TestCase):
    def test_five_pixel_masks_cross_one_percent_body_area(self):
        cases = build_occlusion_cases(72, 32, 67)
        for shape in ("line_5h", "line_5v"):
            case = next(
                item for item in cases
                if item.case_id == f"hp_es__body_interior__{shape}"
            )
            with self.subTest(shape=shape):
                self.assertEqual(case.mask_pixels, 5)
                self.assertEqual(case.body_overlap_pixels, 5)
                self.assertAlmostEqual(case.body_overlap_percent, 500 / 410, places=4)
                self.assertGreater(case.body_overlap_percent, 1.0)
                self.assertAlmostEqual(case.outer_geometry_percent, 500 / (86 * 8), places=4)


if __name__ == "__main__":
    unittest.main()


class RowConsistencyTests(unittest.TestCase):
    def test_rejects_boundary_occlusion_that_changes_only_four_of_five_rows(self):
        image = render_rgb_hud(32, 72, 43, RendererConfig())
        case = next(
            item for item in build_occlusion_cases(32, 72, 43)
            if item.case_id == "hp_es__hp_fill_boundary__line_4v"
        )
        damaged = apply_occlusion(image, case, style="palette_confuser")
        result = detect_hud(damaged)
        self.assertFalse(result.detected)
        self.assertIsNone(result.hp_percent)
        self.assertIsNone(result.es_percent)
        self.assertIsNone(result.mana_percent)

    def test_accepts_low_contrast_tint_when_row_boundaries_remain_consistent(self):
        image = render_rgb_hud(32, 72, 43, RendererConfig())
        case = next(
            item for item in build_occlusion_cases(32, 72, 43)
            if item.case_id == "hp_es__hp_fill_boundary__line_4v"
        )
        damaged = apply_occlusion(image, case, style="soft_tint")
        result = detect_hud(damaged)
        self.assertTrue(result.detected, result.message)
        self.assertEqual(result.hp_pixels, 26)
        self.assertEqual(result.es_pixels, 59)
        self.assertEqual(result.mana_pixels, 35)

    def test_full_height_state_substitution_is_visually_indistinguishable(self):
        # Replacing all five rows of one column with another valid palette state
        # makes a different, fully plausible HUD image. No image-only detector
        # can distinguish that from a genuine one-pixel resource change.
        image = render_rgb_hud(32, 72, 43, RendererConfig())
        case = next(
            item for item in build_occlusion_cases(32, 72, 43)
            if item.case_id == "hp_es__hp_fill_boundary__line_5v"
        )
        damaged = apply_occlusion(image, case, style="palette_confuser")
        result = detect_hud(damaged)
        self.assertTrue(result.detected, result.message)
        self.assertEqual(result.hp_pixels, 27)  # baseline is 26
        self.assertEqual(result.es_pixels, 59)
        self.assertEqual(result.mana_pixels, 35)


class TemporalAmbiguityTests(unittest.TestCase):
    def test_transient_palette_substitution_has_same_trace_as_real_one_pixel_change(self):
        # A full-height one-column palette substitution can look exactly like
        # a genuine one-pixel HP change. Comparing adjacent frames cannot tell
        # which explanation is true when both produce the same observed trace.
        cfg = RendererConfig()
        baseline = render_rgb_hud(72, 32, 67, cfg)
        case = next(
            item for item in build_occlusion_cases(72, 32, 67, cfg)
            if item.case_id == "hp_es__hp_fill_boundary__line_5v"
        )
        substituted = apply_occlusion(baseline, case, style="palette_confuser")

        overlay_trace = [baseline, substituted, baseline]
        legitimate_trace = [
            render_rgb_hud(72, 32, 67, cfg),
            render_rgb_hud(73, 32, 67, cfg),
            render_rgb_hud(72, 32, 67, cfg),
        ]

        def values(frames):
            detections = [detect_hud(frame) for frame in frames]
            self.assertTrue(all(item.detected for item in detections))
            return [
                (item.hp_pixels, item.es_pixels, item.mana_pixels)
                for item in detections
            ]

        self.assertEqual(values(overlay_trace), values(legitimate_trace))
        self.assertEqual(values(overlay_trace), [(59, 26, 55), (60, 26, 55), (59, 26, 55)])
