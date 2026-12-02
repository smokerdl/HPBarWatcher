import struct
import unittest
import zlib

import numpy as np

from tools.hud_lab.body_search import search_hud_by_bodies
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


class BodyOnlyHudSearchTests(unittest.TestCase):
    def test_searches_body_pair_in_small_capture(self):
        hud = make_hud(72, 32, 67)
        # Randomize every pixel outside the two resource bodies. The search
        # must not depend on frame, rails, corners, shadow or background.
        cfg = RendererConfig()
        mask = np.ones(hud.shape[:2], dtype=bool)
        mask[cfg.body_y:cfg.body_y + cfg.body_height,
             cfg.body_x:cfg.body_x + cfg.body_width] = False
        my = cfg.body_y + cfg.mana_y_offset
        mask[my:my + cfg.body_height,
             cfg.body_x:cfg.body_x + cfg.body_width] = False
        rng = np.random.default_rng(20261202)
        hud[mask] = rng.integers(0, 256, size=(int(mask.sum()), 3), dtype=np.uint8)
        result = search_hud_by_bodies(hud)
        self.assertTrue(result.detected, result.message)
        self.assertEqual((result.hp_pixels, result.es_pixels, result.mana_pixels), (59, 26, 55))
        self.assertEqual((result.candidate.hud_x, result.candidate.hud_y), (8, 8))

    def test_finds_moved_hud_in_larger_capture_region(self):
        hud = make_hud(50, 25, 75)
        cfg = RendererConfig()
        # Each frame is searched independently at a different location. There
        # is deliberately no previous-position hint or fixed HUD coordinate.
        for seed, (x, y) in enumerate(((0, 0), (37, 26), (70, 55))):
            canvas = np.full((100, 180, 3), (41, 57, 69), dtype=np.uint8)
            canvas[y:y + hud.shape[0], x:x + hud.shape[1], :] = hud
            # Remove every frame pixel, retaining only the two bodies.
            mask = np.ones(canvas.shape[:2], dtype=bool)
            bx, by = x + cfg.body_x, y + cfg.body_y
            mask[by:by + cfg.body_height, bx:bx + cfg.body_width] = False
            my = by + cfg.mana_y_offset
            mask[my:my + cfg.body_height, bx:bx + cfg.body_width] = False
            rng = np.random.default_rng(7 + seed)
            canvas[mask] = rng.integers(0, 256, size=(int(mask.sum()), 3), dtype=np.uint8)
            result = search_hud_by_bodies(canvas)
            self.assertTrue(result.detected, result.message)
            self.assertEqual((result.candidate.hud_x, result.candidate.hud_y), (x + 8, y + 8))
            self.assertEqual((result.hp_pixels, result.es_pixels, result.mana_pixels), (41, 21, 62))

    def test_rejects_one_sided_edge_occlusion_that_shifts_the_shared_window(self):
        cfg = RendererConfig()
        # Include the resource configurations from the real references where
        # the previous cross-bar check incorrectly accepted an X+1 candidate.
        states = (
            (42.6, 100.0, 100.0),
            (100.0, 0.0, 100.0),
            (43 / 82 * 100, 0.0, 100.0),
            (100.0, 0.0, 45 / 82 * 100),
        )
        for hp, es, mana in states:
            with self.subTest(hp=hp, es=es, mana=mana):
                hud = make_hud(hp, es, mana)
                image = np.full(hud.shape, (174, 146, 111), dtype=np.uint8)

                # Keep only the two bodies. The pixels immediately to their
                # right are palette-like scene colors.
                by, bx = cfg.body_y, cfg.body_x
                my = by + cfg.mana_y_offset
                image[by:by + cfg.body_height, bx:bx + cfg.body_width] = (
                    hud[by:by + cfg.body_height, bx:bx + cfg.body_width]
                )
                image[my:my + cfg.body_height, bx:bx + cfg.body_width] = (
                    hud[my:my + cfg.body_height, bx:bx + cfg.body_width]
                )
                for row in range(cfg.body_height):
                    image[by + row, bx + cfg.body_width] = np.clip(
                        np.asarray(cfg.es_over_empty_rows[row], dtype=np.int16) + 15,
                        0, 255,
                    ).astype(np.uint8)
                    image[my + row, bx + cfg.body_width] = np.clip(
                        np.asarray(cfg.mana_rows[row], dtype=np.int16) + 15,
                        0, 255,
                    ).astype(np.uint8)

                # Reproduce the 3x2 sandy-texture mask centred on the
                # HP/ES left side. It overlaps the first body column in rows 1–2.
                case_x, case_y = bx - 2, by + 1
                yy, xx = np.indices((2, 3))
                grain = (
                    (xx * 17 + yy * 31 + case_x * 7 + case_y * 11) % 13 - 6
                ) * 2
                patch = (
                    np.asarray((174, 146, 111), dtype=np.int16)[None, None, :]
                    + grain[:, :, None]
                )
                image[by + 1:by + 3, bx:bx + 1, :] = np.clip(
                    patch[:, 2:3, :], 0, 255
                ).astype(np.uint8)

                result = search_hud_by_bodies(image)
                self.assertFalse(result.detected, result.message)
                self.assertIsNone(result.hp_pixels)
                self.assertIsNone(result.es_pixels)
                self.assertIsNone(result.mana_pixels)
                self.assertIn("разные координаты", result.message)

    def test_selects_exact_body_position_by_clear_score_margin(self):
        hud = make_hud(72, 32, 67)
        result = search_hud_by_bodies(hud)
        self.assertTrue(result.detected, result.message)
        self.assertGreaterEqual(result.candidate_count, 2)
        self.assertGreaterEqual(result.score_margin, 0.10)
        self.assertEqual((result.candidate.hud_x, result.candidate.hud_y), (8, 8))
        self.assertEqual((result.hp_pixels, result.es_pixels, result.mana_pixels), (59, 26, 55))

    def test_rejects_occluded_body(self):
        hud = make_hud(50, 50, 50)
        hud[9:14, 43:46, :] = (255, 0, 255)
        result = search_hud_by_bodies(hud)
        self.assertFalse(result.detected)
        self.assertIsNone(result.hp_pixels)

    def test_rejects_missing_mana(self):
        hud = make_hud(100, 0, 100)
        hud[16:23, :, :] = 0
        result = search_hud_by_bodies(hud)
        self.assertFalse(result.detected)

    def test_rejects_two_complete_huds_as_ambiguous(self):
        hud = make_hud(100, 0, 100)
        canvas = np.zeros((30, 220, 3), dtype=np.uint8)
        canvas[:, 10:111, :] = hud
        canvas[:, 112:213, :] = hud
        result = search_hud_by_bodies(canvas)
        self.assertFalse(result.detected)
        self.assertGreaterEqual(result.candidate_count, 2)
        self.assertIsNone(result.hp_pixels)


if __name__ == "__main__":
    unittest.main()
