import tempfile
import unittest
from pathlib import Path

from tools.hud_lab.render_hp_es import (
    RendererConfig,
    _filled_pixels,
    render_hp_es,
    render_hud,
    write_frame,
    render_matrix,
)


class HudRendererTests(unittest.TestCase):
    def test_percentage_to_pixel_count(self):
        self.assertEqual(_filled_pixels(0, 82), 0)
        self.assertEqual(_filled_pixels(50, 82), 41)
        self.assertEqual(_filled_pixels(100, 82), 82)
        self.assertEqual(_filled_pixels(28 / 54 * 100, 82), 43)

    def test_output_is_rgba_png_with_expected_dimensions(self):
        width, height, png = render_hp_es(100, 0)
        self.assertEqual((width, height), (101, 30))
        self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertIn(b"IHDR", png)
        self.assertIn(b"IDAT", png)
        self.assertIn(b"IEND", png)

    def test_invalid_percentages_are_rejected(self):
        for value in (-0.1, 100.1, float("nan"), float("inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    render_hp_es(value, 0)

    def test_independent_hp_and_es_extents(self):
        config = RendererConfig()
        _, _, no_es = render_hp_es(50, 0, config)
        _, _, full_es = render_hp_es(50, 100, config)
        self.assertNotEqual(no_es, full_es)

    def test_rectangular_corner_pixels(self):
        import struct
        import zlib
        _, _, png = render_hp_es(100, 0)
        pos = 8
        compressed = b""
        while pos < len(png):
            length = struct.unpack(">I", png[pos:pos + 4])[0]
            kind = png[pos + 4:pos + 8]
            data = png[pos + 8:pos + 8 + length]
            pos += 12 + length
            if kind == b"IDAT":
                compressed += data
            elif kind == b"IEND":
                break
        raw = zlib.decompress(compressed)
        stride = 101 * 4
        def px(x, y):
            row = raw[y * (stride + 1) + 1:y * (stride + 1) + 1 + stride]
            i = x * 4
            return tuple(row[i:i + 4])
        self.assertEqual(px(8, 8), (22, 14, 10, 255))
        self.assertEqual(px(9, 8), (46, 29, 23, 255))
        self.assertEqual(px(92, 8), (48, 32, 26, 255))
        self.assertEqual(px(93, 8), (23, 15, 10, 255))
        self.assertEqual(px(8, 9), (21, 9, 7, 255))
        self.assertEqual(px(9, 9), (53, 31, 25, 255))
        self.assertEqual(px(92, 9), (55, 35, 29, 255))
        self.assertEqual(px(93, 9), (17, 8, 6, 255))

    def test_es_brightens_both_horizontal_frame_edges_only_under_es(self):
        import struct
        import zlib
        config = RendererConfig()
        _, _, png = render_hp_es(100, 50, config)
        pos = 8
        compressed = b""
        while pos < len(png):
            length = struct.unpack(">I", png[pos:pos + 4])[0]
            kind = png[pos + 4:pos + 8]
            data = png[pos + 8:pos + 8 + length]
            pos += 12 + length
            if kind == b"IDAT":
                compressed += data
            elif kind == b"IEND":
                break
        raw = zlib.decompress(compressed)
        stride = 101 * 4
        def px(x, y):
            row = raw[y * (stride + 1) + 1:y * (stride + 1) + 1 + stride]
            i = x * 4
            return tuple(row[i:i + 4])
        self.assertEqual(px(20, config.top_y), (*config.top_frame_es, 255))
        self.assertEqual(px(20, config.bottom_y), (*config.bottom_frame_es, 255))
        self.assertEqual(px(60, config.top_y), (*config.top_frame_dark, 255))
        self.assertEqual(px(60, config.bottom_y), (*config.bottom_frame, 255))
        self.assertEqual(px(20, config.bottom_shadow_y), (*config.bottom_shadow, 255))

    def test_matrix_has_all_hp_es_combinations(self):
        with tempfile.TemporaryDirectory() as temp:
            items = render_matrix(Path(temp), RendererConfig())
            self.assertEqual(len(items), 180)
            self.assertEqual(len(list(Path(temp).glob("*.png"))), 180)
            self.assertTrue((Path(temp) / "manifest.json").exists())
            self.assertEqual(
                {(item["hp_percent"], item["es_percent"], item["mana_percent"]) for item in items},
                {(hp, es, mana) for hp in (0.0, 25.0, 42.6, 50.0, 75.0, 100.0)
                 for es in (0.0, 25.0, 50.0, 75.0, 100.0)
                 for mana in (0.0, 25.0, 50.0, 75.0, 85.0, 100.0)},
            )

    def test_full_hud_dimensions(self):
        width, height, png = render_hud(50, 25, 75)
        self.assertEqual((width, height), (101, 30))
        self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))

    def test_mana_palette_and_frame_are_rendered_consistently(self):
        import struct
        import zlib
        config = RendererConfig()
        self.assertEqual(config.mana_empty_rows, (

            (50, 26, 19), (43, 22, 16), (36, 18, 14),

            (29, 15, 12), (37, 22, 17),

        ))

        _, _, png = render_hud(100, 0, 100, config)
        pos = 8
        compressed = b""
        while pos < len(png):
            length = struct.unpack(">I", png[pos:pos + 4])[0]
            kind = png[pos + 4:pos + 8]
            data = png[pos + 8:pos + 8 + length]
            pos += 12 + length
            if kind == b"IDAT":
                compressed += data
            elif kind == b"IEND":
                break
        raw = zlib.decompress(compressed)
        stride = 101 * 4
        def px(x, y):
            row = raw[y * (stride + 1) + 1:y * (stride + 1) + 1 + stride]
            i = x * 4
            return tuple(row[i:i + 4])
        for row, color in enumerate(config.mana_rows):
            self.assertEqual(px(30, config.body_y + config.mana_y_offset + row), (*color, 255))
        self.assertEqual(px(30, config.top_y + config.mana_y_offset), (*config.mana_top_frame, 255))
        self.assertEqual(
            px(30, config.bottom_y + config.mana_y_offset),
            (*config.mana_bottom_frame, 255),
        )
        self.assertEqual(
            px(8, config.body_y + config.mana_y_offset),
            (*config.mana_left_side_rows[0][0], 255),
        )
        self.assertEqual(
            px(92, config.body_y + config.mana_y_offset),
            (*config.mana_right_side_rows[0][0], 255),
        )
        self.assertEqual(
            px(8, config.bottom_y + config.mana_y_offset),
            (*config.mana_bottom_left_corner[0], 255),
        )
        self.assertEqual(
            px(93, config.bottom_y + config.mana_y_offset),
            (*config.mana_bottom_right_corner[1], 255),
        )
        # The reference Mana bar has no separate dark shadow row below its frame.
        self.assertEqual(
            px(30, config.bottom_shadow_y + config.mana_y_offset)[3],
            0,
        )

        # A depleted Mana bar uses its own empty-track palette.
        _, _, partial_png = render_hud(100, 0, 50, config)
        pos = 8
        compressed = bytearray()
        while pos < len(partial_png):
            length = struct.unpack(">I", partial_png[pos:pos + 4])[0]
            kind = partial_png[pos + 4:pos + 8]
            data = partial_png[pos + 8:pos + 8 + length]
            pos += 12 + length
            if kind == b"IDAT":
                compressed.extend(data)
            elif kind == b"IEND":
                break
        raw = zlib.decompress(bytes(compressed))
        for row, color in enumerate(config.mana_empty_rows):
            self.assertEqual(
                px(80, config.body_y + config.mana_y_offset + row),
                (*color, 255),
            )

    def test_frame_is_written(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "frame.png"
            result = write_frame(path, 50, 50, RendererConfig())
            self.assertTrue(path.exists())
            self.assertEqual(result["width"], 101)
            self.assertEqual(result["height"], 30)


if __name__ == "__main__":
    unittest.main()
