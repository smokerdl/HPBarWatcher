import base64
import struct
import unittest
import zlib

import numpy as np

from tools.hud_lab.body_search import search_hud_by_bodies
from tools.hud_lab.render_hp_es import RendererConfig, render_hud
from app.vision.bar_detector import BarDetector
from app.vision.hud_body_detector import (
    BodyOnlyHUDDetector,
    HUDSearchConfig,
    _fit_hp_es_body_with_row_consensus,
)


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


def make_full_es_overlap_capture() -> np.ndarray:
    """Rebuild a minimal noisy capture of the 2026-12-11 full-ES case.

    The compressed payload contains only the two 5x84-pixel resource strips
    from the user's control screenshot; no desktop or game-scene pixels.
    """
    encoded = (
        "eNrrvXiw9+LBPuzoAAq6hCGCJouGkAUJmoCsBlk7msn4HYBmBaZ7YMhcWVaQgy16UWbUogwgCUdRQHIxWHAxCgMZERREaEcViVqMxfAovFrIdgay4Wiy5kqyguxslovdIMgCCeHnYooTVDBQGnEpg/jdrTHQrTEIhgJhKAgDgcUbkKQasCoLwlATiKQXL0JXTJ5FmH7BgkwUZfjYWUtWTClGoKkwcmrxyuGFVqAgY5DfWUQtW8GoTdSqVdSqbYQgUFnHzibjsY4ItHaYIUh+l/KaI+UJRLOlPIhA7ljRrCGFQA42U5QVYGcVtagCIfMqESKRGQgJm1WCkCkQVUCRSTkUwUVMKyHKIFpEzClGyFabIVtdgdvqSqxWQ/I7v3osrxoeFIfKIMiNw5AlUiUmlzwbYQy4v9TREZ9GrLGiNB8HKwDEtsDi"
    )
    strips = np.frombuffer(
        zlib.decompress(base64.b64decode(encoded)), dtype=np.uint8
    ).reshape(10, 84, 3)
    rng = np.random.default_rng(1)
    capture = rng.integers(0, 256, size=(46, 119, 3), dtype=np.uint8)
    capture[18:23, 19:103] = strips[:5]
    capture[26:31, 19:103] = strips[5:]
    return capture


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
        canvas = np.full((90, 180, 3), (41, 57, 69), dtype=np.uint8)
        x, y = 37, 26
        canvas[y:y + hud.shape[0], x:x + hud.shape[1], :] = hud
        # Remove every frame pixel, retaining only the two bodies.
        cfg = RendererConfig()
        mask = np.ones(canvas.shape[:2], dtype=bool)
        bx, by = x + cfg.body_x, y + cfg.body_y
        mask[by:by + cfg.body_height, bx:bx + cfg.body_width] = False
        my = by + cfg.mana_y_offset
        mask[my:my + cfg.body_height, bx:bx + cfg.body_width] = False
        rng = np.random.default_rng(7)
        canvas[mask] = rng.integers(0, 256, size=(int(mask.sum()), 3), dtype=np.uint8)
        result = search_hud_by_bodies(canvas)
        self.assertTrue(result.detected, result.message)
        self.assertEqual((result.candidate.hud_x, result.candidate.hud_y), (x + 8, y + 8))
        self.assertEqual((result.hp_pixels, result.es_pixels, result.mana_pixels), (41, 21, 62))

    def test_application_accepts_one_ambiguous_hp_es_row_at_full_fill(self):
        hud = make_hud(100, 100, 100)
        config = RendererConfig()
        # This is the upper-row color measured in the problematic character's
        # full-HP/full-ES capture. On its own, it slightly prefers ES-only,
        # while the other four rows and the complete body identify 100/100.
        hud[
            config.body_y,
            config.body_x : config.body_x + config.body_width,
        ] = (127, 190, 160)

        readout = BarDetector().detect(hud)

        self.assertTrue(readout.detected, readout.message)
        self.assertEqual((readout.hp, readout.es, readout.mana), (100.0, 100.0, 100.0))
        self.assertEqual((readout.bar_x, readout.hp_y), (8, 11.0))

    def test_full_es_detection_groups_adjacent_windows_of_the_same_bars(self):
        capture = make_full_es_overlap_capture()

        body_result = BodyOnlyHUDDetector().detect(capture)
        readout = BarDetector().detect(capture)

        self.assertTrue(body_result.detected, body_result.message)
        self.assertEqual(body_result.candidate_count, 1)
        self.assertIsNone(body_result.score_margin)
        self.assertEqual((body_result.candidate.hud_x, body_result.candidate.hud_y), (17, 17))
        self.assertTrue(readout.detected, readout.message)
        self.assertEqual((readout.hp, readout.es, readout.mana), (100.0, 100.0, 100.0))

    def test_hp_es_consensus_fallback_rejects_two_conflicting_rows(self):
        config = RendererConfig()
        body = np.empty(
            (config.body_height, config.body_width, 3),
            dtype=np.int16,
        )
        for row in range(config.body_height):
            if row < 2:
                color = config.es_over_empty_rows[row]
            else:
                color = config.es_over_hp_rows[row]
            body[row, :, :] = color

        fit = _fit_hp_es_body_with_row_consensus(
            body, HUDSearchConfig().renderer
        )

        self.assertIsNone(fit)

    def test_selects_exact_body_position_by_clear_score_margin(self):
        hud = make_hud(72, 32, 67)
        result = search_hud_by_bodies(hud)
        self.assertTrue(result.detected, result.message)
        self.assertGreaterEqual(result.candidate_count, 2)
        self.assertGreaterEqual(result.score_margin, 0.10)
        self.assertEqual((result.candidate.hud_x, result.candidate.hud_y), (8, 8))
        self.assertEqual((result.hp_pixels, result.es_pixels, result.mana_pixels), (59, 26, 55))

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


def test_batched_validator_matches_scalar_reference():
    from app.vision.hud_body_detector import (
        HUDSearchConfig,
        _validate_body_pair,
        _validate_body_pairs_batch,
    )

    hud = make_hud(63, 24, 77)
    canvas = np.full((75, 170, 3), (43, 51, 62), dtype=np.uint8)
    hud_x, hud_y = 32, 19
    canvas[hud_y:hud_y + hud.shape[0], hud_x:hud_x + hud.shape[1], :] = hud
    cfg = HUDSearchConfig(renderer=RendererConfig())
    rng = np.random.default_rng(20261203)

    body_xs = np.concatenate((
        np.asarray([hud_x + cfg.renderer.body_x], dtype=np.intp),
        rng.integers(25, 65, size=48, dtype=np.intp),
    ))
    body_ys = np.concatenate((
        np.asarray([hud_y + cfg.renderer.body_y], dtype=np.intp),
        rng.integers(15, 45, size=48, dtype=np.intp),
    ))

    batched = _validate_body_pairs_batch(
        canvas.astype(np.int16), body_xs, body_ys, cfg, batch_size=13
    )
    batched_by_position = {
        (candidate.body_x, candidate.body_y): candidate
        for candidate in batched
    }
    for body_x, body_y in zip(body_xs, body_ys):
        scalar = _validate_body_pair(
            canvas.astype(np.int16), int(body_x), int(body_y), cfg
        )
        batched_candidate = batched_by_position.get((int(body_x), int(body_y)))
        assert scalar == batched_candidate
