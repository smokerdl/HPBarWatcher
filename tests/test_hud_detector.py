import struct
import unittest
import zlib

import numpy as np

from tools.hud_lab.detector import detect_hud
from tools.hud_lab.render_hp_es import RendererConfig, render_hud


def decode_rgba_png(png: bytes) -> np.ndarray:
    pos = 8
    compressed = bytearray()
    while pos < len(png):
        size = struct.unpack(">I", png[pos:pos + 4])[0]
        kind = png[pos + 4:pos + 8]
        data = png[pos + 8:pos + 8 + size]
        pos += size + 12
        if kind == b"IDAT":
            compressed.extend(data)
        elif kind == b"IEND":
            break
    width, height = struct.unpack(">II", png[16:24])
    raw = zlib.decompress(bytes(compressed))
    stride = width * 4
    image = np.empty((height, width, 3), dtype=np.uint8)
    for y in range(height):
        row = np.frombuffer(
            raw[y * (stride + 1) + 1:y * (stride + 1) + 1 + stride],
            dtype=np.uint8,
        ).reshape(width, 4)
        image[y] = row[:, :3]
    return image


def make_hud(hp: float, es: float, mana: float) -> np.ndarray:
    _, _, png = render_hud(hp, es, mana)
    return decode_rgba_png(png)


class HudDetectorTests(unittest.TestCase):
    def test_detects_standard_resource_states(self):
        cases = (
            (100.0, 0.0, 100.0, 82, 0, 82),
            (50.0, 50.0, 50.0, 41, 41, 41),
            (20 / 54 * 100, 100.0, 100.0, 30, 82, 82),
        )
        for hp, es, mana, hp_px, es_px, mana_px in cases:
            with self.subTest(hp=hp, es=es, mana=mana):
                result = detect_hud(make_hud(hp, es, mana))
                self.assertTrue(result.detected, result.message)
                self.assertEqual(result.hp_pixels, hp_px)
                self.assertEqual(result.es_pixels, es_px)
                self.assertEqual(result.mana_pixels, mana_px)

    def test_finds_hud_moved_inside_a_larger_capture_region(self):
        hud = make_hud(50, 25, 75)
        canvas = np.full((90, 180, 3), (41, 57, 69), dtype=np.uint8)
        x, y = 37, 26
        canvas[y:y + hud.shape[0], x:x + hud.shape[1], :] = hud
        result = detect_hud(canvas)
        self.assertTrue(result.detected, result.message)
        self.assertEqual((result.x, result.y), (x + 8, y + 8))


    def test_rejects_occluded_body_without_returning_percentages(self):
        hud = make_hud(50, 50, 50)
        hud[9:14, 43:46, :] = (255, 0, 255)
        result = detect_hud(hud)
        self.assertFalse(result.detected)
        self.assertIsNone(result.hp_percent)
        self.assertIsNone(result.es_percent)
        self.assertIsNone(result.mana_percent)

    def test_rejects_missing_mana_bar(self):
        hud = make_hud(100, 0, 100)
        hud[16:23, :, :] = 0
        result = detect_hud(hud)
        self.assertFalse(result.detected)
        self.assertIsNone(result.hp_percent)


    def test_rejects_mana_bar_with_wrong_horizontal_alignment(self):
        hud = make_hud(100, 0, 100)
        canvas = np.zeros((30, 110, 3), dtype=np.uint8)
        canvas[:, :101, :] = hud
        canvas[16:23, 5:106, :] = hud[16:23, :, :]
        result = detect_hud(canvas)
        self.assertFalse(result.detected)
        self.assertIsNone(result.mana_percent)

    def test_rejects_two_complete_hud_candidates_as_ambiguous(self):
        hud = make_hud(100, 0, 100)
        canvas = np.zeros((30, 220, 3), dtype=np.uint8)
        canvas[:, 10:111, :] = hud
        canvas[:, 112:213, :] = hud
        result = detect_hud(canvas)
        self.assertFalse(result.detected)
        self.assertGreaterEqual(result.candidate_count, 2)
        self.assertIsNone(result.hp_percent)


    def test_mana_top_edge_changes_at_the_fill_boundary(self):
        config = RendererConfig()
        filled_pixels = 45
        hud = make_hud(100, 0, filled_pixels / config.body_width * 100)
        top_y = config.top_y + config.mana_y_offset
        filled_edge = hud[top_y, config.body_x + filled_pixels - 1]
        empty_edge = hud[top_y, config.body_x + filled_pixels]
        self.assertTrue(np.array_equal(filled_edge, config.mana_top_frame))
        self.assertTrue(np.array_equal(empty_edge, config.mana_empty_top_frame))
        result = detect_hud(hud)
        self.assertTrue(result.detected, result.message)
        self.assertEqual(result.mana_pixels, filled_pixels)

    def test_accepts_dark_background_shading_in_calibrated_lower_corners(self):
        hud = make_hud(100, 100, 100)
        config = RendererConfig()
        right_x = config.side_right_x
        hp_bottom = config.bottom_y
        hp_shadow = config.bottom_shadow_y
        mana_bottom = config.bottom_y + config.mana_y_offset

        # Exact lower-corner colors observed in the known-good 075329 reference.
        hud[hp_bottom, config.side_left_x] = (7, 5, 6)
        hud[hp_bottom, right_x + 1] = (22, 20, 23)
        hud[hp_shadow, config.side_left_x] = (7, 7, 9)
        hud[hp_shadow, right_x + 1] = (14, 12, 15)
        hud[mana_bottom, config.side_left_x] = (8, 9, 13)
        hud[mana_bottom, right_x + 1] = (14, 14, 22)

        result = detect_hud(hud)
        self.assertTrue(result.detected, result.message)
        self.assertEqual((result.hp_pixels, result.es_pixels, result.mana_pixels), (82, 82, 82))

    def test_accepts_interpolated_background_shading_between_known_references(self):
        hud = make_hud(100, 100, 100)
        config = RendererConfig()
        right_x = config.side_right_x
        hp_bottom = config.bottom_y
        hp_shadow = config.bottom_shadow_y
        mana_bottom = config.bottom_y + config.mana_y_offset

        # Midpoints between the dark and bright valid-reference samples.
        hud[hp_bottom, config.side_left_x] = (36, 29, 24)
        hud[hp_bottom, right_x + 1] = (42, 36, 32)
        hud[hp_shadow, config.side_left_x] = (49, 42, 32)
        hud[hp_shadow, right_x + 1] = (55, 46, 41)
        hud[mana_bottom, config.side_left_x] = (64, 54, 45)
        hud[mana_bottom, right_x + 1] = (49, 43, 40)

        result = detect_hud(hud)
        self.assertTrue(result.detected, result.message)
        self.assertEqual((result.hp_pixels, result.es_pixels, result.mana_pixels), (82, 82, 82))

    def test_accepts_brighter_background_extrapolation_at_all_lower_corners(self):
        hud = make_hud(100, 100, 100)
        config = RendererConfig()
        right_x = config.side_right_x
        mana_bottom = config.bottom_y + config.mana_y_offset
        corners = (
            (config.bottom_y, config.side_left_x, (69, 58, 46)),
            (config.bottom_y, right_x + 1, (66, 56, 45)),
            (config.bottom_shadow_y, config.side_left_x, (96, 80, 64)),
            (config.bottom_shadow_y, right_x + 1, (100, 85, 70)),
            (mana_bottom, config.side_left_x, (124, 104, 82)),
            (mana_bottom, right_x + 1, (88, 76, 62)),
        )
        # Each color is 6.93 RGB units beyond the bright edge of its
        # three-reference envelope; the configured tolerance is 8.
        for y, x, color in corners:
            hud[y, x] = color

        result = detect_hud(hud)
        self.assertTrue(result.detected, result.message)
        self.assertEqual((result.hp_pixels, result.es_pixels, result.mana_pixels), (82, 82, 82))

    def test_accepts_darker_background_extrapolation_at_all_lower_corners(self):
        hud = make_hud(100, 100, 100)
        config = RendererConfig()
        right_x = config.side_right_x
        mana_bottom = config.bottom_y + config.mana_y_offset
        corners = (
            (config.bottom_y, config.side_left_x, (5, 3, 4)),
            (config.bottom_y, right_x + 1, (18, 16, 19)),
            (config.bottom_shadow_y, config.side_left_x, (5, 5, 7)),
            (config.bottom_shadow_y, right_x + 1, (10, 8, 11)),
            (mana_bottom, config.side_left_x, (4, 5, 9)),
            (mana_bottom, right_x + 1, (10, 10, 18)),
        )
        # These values extend the dark edge of the reference envelope by
        # 3.46–6.93 RGB units without changing any frame geometry.
        for y, x, color in corners:
            hud[y, x] = color

        result = detect_hud(hud)
        self.assertTrue(result.detected, result.message)
        self.assertEqual((result.hp_pixels, result.es_pixels, result.mana_pixels), (82, 82, 82))

    def test_rejects_black_occlusion_at_each_background_sensitive_corner(self):
        config = RendererConfig()
        right_x = config.side_right_x
        mana_bottom = config.bottom_y + config.mana_y_offset
        corners = (
            (config.bottom_y, config.side_left_x),
            (config.bottom_y, right_x + 1),
            (config.bottom_shadow_y, config.side_left_x),
            (config.bottom_shadow_y, right_x + 1),
            (mana_bottom, config.side_left_x),
            (mana_bottom, right_x + 1),
        )
        for y, x in corners:
            with self.subTest(y=y, x=x):
                hud = make_hud(100, 100, 100)
                hud[y, x] = (0, 0, 0)
                result = detect_hud(hud)
                self.assertFalse(result.detected, result.message)
                self.assertIsNone(result.hp_percent)
