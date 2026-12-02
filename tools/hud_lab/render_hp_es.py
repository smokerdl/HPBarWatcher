"""Configurable first-pass HP/ES HUD renderer for the local visual lab.

This module is deliberately independent of the production detector and uses
only the Python standard library. Palette values are sampled/approximated
from the current PNG references; geometry and colors remain provisional.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class RendererConfig:
    canvas_width: int = 101
    canvas_height: int = 30
    body_x: int = 10
    body_y: int = 9
    body_width: int = 82
    body_height: int = 5
    side_left_x: int = 8
    side_right_x: int = 92
    top_y: int = 8
    bottom_y: int = 14
    bottom_shadow_y: int = 15
    left_side_rows: tuple[tuple[tuple[int, int, int], tuple[int, int, int]], ...] = (
        ((21, 9, 7), (53, 31, 25)), ((20, 9, 7), (51, 31, 26)),
        ((21, 9, 7), (51, 31, 26)), ((21, 9, 7), (51, 31, 26)),
        ((18, 9, 7), (49, 31, 27)),
    )
    right_side_rows: tuple[tuple[tuple[int, int, int], tuple[int, int, int]], ...] = (
        ((55, 35, 29), (17, 8, 6)), ((55, 34, 29), (17, 7, 6)),
        ((54, 34, 29), (17, 7, 5)), ((51, 33, 28), (14, 7, 4)),
        ((51, 33, 28), (14, 7, 4)),
    )
    top_left_corner: tuple[tuple[int, int, int], ...] = ((22, 14, 10), (46, 29, 23))
    top_right_corner: tuple[tuple[int, int, int], ...] = ((48, 32, 26), (23, 15, 10))
    bottom_left_corner: tuple[tuple[int, int, int], ...] = ((39, 30, 22), (38, 26, 21))
    bottom_right_corner: tuple[tuple[int, int, int], ...] = ((37, 24, 20), (66, 52, 37))
    shadow_left_corner: tuple[tuple[int, int, int], ...] = ((75, 59, 46), (30, 21, 15))
    shadow_right_corner: tuple[tuple[int, int, int], ...] = ((31, 20, 15), (83, 66, 49))
    hp_rows: tuple[tuple[int, int, int], ...] = (
        (29, 97, 35), (31, 142, 45), (29, 141, 45),
        (30, 100, 37), (27, 73, 30),
    )
    empty_rows: tuple[tuple[int, int, int], ...] = (
        (52, 27, 20), (46, 24, 17), (39, 18, 14),
        (31, 17, 13), (28, 15, 10),
    )
    es_over_hp_rows: tuple[tuple[int, int, int], ...] = (
        (138, 201, 177), (75, 159, 88), (56, 149, 69),
        (81, 130, 95), (135, 194, 177),
    )
    es_over_empty_rows: tuple[tuple[int, int, int], ...] = (
        (144, 183, 175), (82, 81, 78), (62, 57, 55),
        (82, 90, 89), (135, 184, 175),
    )
    top_frame_dark: tuple[int, int, int] = (46, 42, 26)
    top_frame_es: tuple[int, int, int] = (87, 117, 110)
    bottom_frame: tuple[int, int, int] = (47, 33, 25)
    bottom_frame_es: tuple[int, int, int] = (54, 51, 45)
    bottom_shadow: tuple[int, int, int] = (35, 22, 19)
    draw_bottom_shadow: bool = True
    mana_rows: tuple[tuple[int, int, int], ...] = (
        (24, 63, 149), (29, 74, 180), (24, 65, 143),
        (18, 51, 116), (22, 32, 77),
    )
    mana_empty_rows: tuple[tuple[int, int, int], ...] = (
        (50, 26, 19), (43, 22, 16), (36, 18, 14),
        (29, 15, 12), (37, 22, 17),
    )
    mana_top_frame: tuple[int, int, int] = (16, 33, 78)
    mana_empty_top_frame: tuple[int, int, int] = (53, 27, 21)
    mana_bottom_frame: tuple[int, int, int] = (31, 19, 17)
    mana_left_side_rows: tuple[tuple[tuple[int, int, int], tuple[int, int, int]], ...] = (
        ((20, 9, 7), (51, 31, 26)),
        ((20, 9, 7), (51, 31, 26)),
        ((23, 11, 9), (51, 32, 27)),
        ((22, 11, 9), (50, 32, 27)),
        ((22, 14, 9), (48, 31, 26)),
    )
    mana_right_side_rows: tuple[tuple[tuple[int, int, int], tuple[int, int, int]], ...] = (
        ((55, 34, 29), (17, 7, 6)),
        ((55, 34, 29), (17, 7, 6)),
        ((53, 33, 28), (15, 7, 5)),
        ((51, 33, 28), (14, 7, 4)),
        ((48, 31, 26), (23, 15, 9)),
    )
    mana_top_left_corner: tuple[tuple[int, int, int], ...] = (
        (23, 12, 9), (53, 32, 25),
    )
    mana_top_right_corner: tuple[tuple[int, int, int], ...] = (
        (53, 34, 28), (23, 14, 9),
    )
    mana_bottom_left_corner: tuple[tuple[int, int, int], ...] = (
        (94, 75, 56), (33, 24, 18),
    )
    mana_bottom_right_corner: tuple[tuple[int, int, int], ...] = (
        (22, 15, 10), (84, 65, 48),
    )
    mana_draw_bottom_shadow: bool = False
    mana_y_offset: int = 8


def _clamp_percent(value: float, name: str) -> float:
    value = float(value)
    if not math.isfinite(value) or not 0.0 <= value <= 100.0:
        raise ValueError(f"{name} must be a finite percentage from 0 to 100")
    return value


def _filled_pixels(percent: float, width: int) -> int:
    """Map a percentage to a left-anchored integer pixel count."""
    return max(0, min(width, int(math.floor(width * percent / 100.0 + 0.5))))


def _chunk(kind: bytes, data: bytes) -> bytes:
    payload = kind + data
    return struct.pack(">I", len(data)) + payload + struct.pack(">I", zlib.crc32(payload) & 0xFFFFFFFF)


def encode_png_rgba(width: int, height: int, pixels: bytearray) -> bytes:
    stride = width * 4
    raw = b"".join(b"\x00" + bytes(pixels[y * stride:(y + 1) * stride]) for y in range(height))
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0))
        + _chunk(b"IDAT", zlib.compress(raw, 9))
        + _chunk(b"IEND", b"")
    )


def render_hp_es(
    hp_percent: float,
    es_percent: float,
    config: RendererConfig = RendererConfig(),
) -> tuple[int, int, bytes]:
    """Render a transparent RGBA crop containing only the HP/ES bar."""
    hp = _clamp_percent(hp_percent, "HP")
    es = _clamp_percent(es_percent, "ES")
    w, h = config.canvas_width, config.canvas_height
    if config.body_height != len(config.hp_rows):
        raise ValueError("body_height must match the configured row palettes")
    for palette in (config.empty_rows, config.es_over_hp_rows, config.es_over_empty_rows):
        if len(palette) != config.body_height:
            raise ValueError("all body palettes must match body_height")

    pixels = bytearray(w * h * 4)

    def put(x: int, y: int, rgb: tuple[int, int, int]) -> None:
        if 0 <= x < w and 0 <= y < h:
            i = (y * w + x) * 4
            pixels[i:i + 4] = bytes((*rgb, 255))

    hp_px = _filled_pixels(hp, config.body_width)
    es_px = _filled_pixels(es, config.body_width)

    # Explicit square corner pixels join the horizontal and vertical frame.
    for offset in range(2):
        put(config.side_left_x + offset, config.top_y, config.top_left_corner[offset])
        put(config.side_right_x + offset, config.top_y, config.top_right_corner[offset])
        put(config.side_left_x + offset, config.bottom_y, config.bottom_left_corner[offset])
        put(config.side_right_x + offset, config.bottom_y, config.bottom_right_corner[offset])
        if config.draw_bottom_shadow:
            put(config.side_left_x + offset, config.bottom_shadow_y, config.shadow_left_corner[offset])
            put(config.side_right_x + offset, config.bottom_shadow_y, config.shadow_right_corner[offset])

    # Horizontal top edge: ES brightens the inner edge only.
    for dx in range(config.body_width):
        put(config.body_x + dx, config.top_y,
            config.top_frame_es if dx < es_px else config.top_frame_dark)

    # Independent HP fill and ES overlay produce four logical pixel states.
    for dy in range(config.body_height):
        for dx in range(config.body_width):
            has_hp = dx < hp_px
            has_es = dx < es_px
            if has_hp and has_es:
                color = config.es_over_hp_rows[dy]
            elif has_hp:
                color = config.hp_rows[dy]
            elif has_es:
                color = config.es_over_empty_rows[dy]
            else:
                color = config.empty_rows[dy]
            put(config.body_x + dx, config.body_y + dy, color)

    # Asymmetric measured side profiles; ES does not brighten vertical edges.
    for dy in range(config.body_height):
        for offset in range(2):
            put(config.side_left_x + offset, config.body_y + dy, config.left_side_rows[dy][offset])
            put(config.side_right_x + offset, config.body_y + dy, config.right_side_rows[dy][offset])

    # Lower edge and shadow remain dark even when ES is present.
    for dx in range(config.body_width):
        x = config.body_x + dx
        put(x, config.bottom_y,
            config.bottom_frame_es if dx < es_px else config.bottom_frame)
        if config.draw_bottom_shadow:
            put(x, config.bottom_shadow_y, config.bottom_shadow)

    return w, h, encode_png_rgba(w, h, pixels)



def render_hud(hp_percent: float, es_percent: float, mana_percent: float, config: RendererConfig = RendererConfig()) -> tuple[int, int, bytes]:
    """Render stacked HP/ES and Mana bars with separate frame profiles."""
    from dataclasses import replace
    hp=_clamp_percent(hp_percent,"HP"); es=_clamp_percent(es_percent,"ES"); mana=_clamp_percent(mana_percent,"Mana")
    width,height,hp_png=render_hp_es(hp,es,config)
    def decode(png):
        pos=8; compressed=bytearray()
        while pos<len(png):
            length=struct.unpack(">I",png[pos:pos+4])[0]; kind=png[pos+4:pos+8]; data=png[pos+8:pos+8+length]; pos+=12+length
            if kind==b"IDAT": compressed.extend(data)
            elif kind==b"IEND": break
        return zlib.decompress(bytes(compressed))
    stride=width*4; raw=decode(hp_png); pixels=bytearray(width*height*4)
    for y in range(height):
        off=y*(stride+1)+1; pixels[y*stride:(y+1)*stride]=raw[off:off+stride]
    mc = replace(
        config,
        body_y=config.body_y + config.mana_y_offset,
        top_y=config.top_y + config.mana_y_offset,
        bottom_y=config.bottom_y + config.mana_y_offset,
        bottom_shadow_y=config.bottom_shadow_y + config.mana_y_offset,
        hp_rows=config.mana_rows,
        empty_rows=config.mana_empty_rows,
        es_over_hp_rows=config.mana_rows,
        es_over_empty_rows=config.mana_empty_rows,
        left_side_rows=config.mana_left_side_rows,
        right_side_rows=config.mana_right_side_rows,
        top_left_corner=config.mana_top_left_corner,
        top_right_corner=config.mana_top_right_corner,
        bottom_left_corner=config.mana_bottom_left_corner,
        bottom_right_corner=config.mana_bottom_right_corner,
        bottom_frame=config.mana_bottom_frame,
        bottom_frame_es=config.mana_bottom_frame,
        top_frame_dark=config.mana_empty_top_frame,
        top_frame_es=config.mana_top_frame,
        draw_bottom_shadow=config.mana_draw_bottom_shadow,
    )
    _,_,mana_png=render_hp_es(mana,mana,mc); mr=decode(mana_png)
    for y in range(height):
        row=mr[y*(stride+1)+1:y*(stride+1)+1+stride]
        for x in range(width):
            i=x*4
            if row[i+3]: pixels[y*stride+i:y*stride+i+4]=row[i:i+4]
    return width,height,encode_png_rgba(width,height,pixels)

def write_hud_frame(path: Path,hp: float,es: float,mana: float,config: RendererConfig) -> dict:
    width,height,png=render_hud(hp,es,mana,config); path.parent.mkdir(parents=True,exist_ok=True); path.write_bytes(png)
    return {"file":str(path),"width":width,"height":height,"hp_percent":hp,"es_percent":es,"mana_percent":mana,"format":"RGBA PNG","background":"transparent"}

def write_frame(path: Path, hp: float, es: float, config: RendererConfig) -> dict:
    width, height, png = render_hp_es(hp, es, config)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)
    return {
        "file": str(path),
        "width": width,
        "height": height,
        "hp_percent": hp,
        "es_percent": es,
        "format": "RGBA PNG",
        "background": "transparent",
    }


def render_reference_set(output_dir: Path, config: RendererConfig) -> list[dict]:
    cases = (
        ("hp100_es0.png", 100.0, 0.0),
        ("hp51_85_es0.png", 28 / 54 * 100, 0.0),
        ("hp100_es50.png", 100.0, 50.0),
        ("hp42_6_es100.png", 42.6, 100.0),
    )
    results = [write_frame(output_dir / name, hp, es, config) for name, hp, es in cases]
    manifest = {
        "renderer": "tools/hud_lab/render_hp_es.py",
        "note": "First structural prototype; palette and geometry are provisional.",
        "config": asdict(config),
        "frames": results,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return results



def render_matrix(output_dir: Path, config: RendererConfig) -> list[dict]:
    """Generate a 6 x 5 x 6 full-HUD matrix (180 frames)."""
    hp_values=(0.0,25.0,42.6,50.0,75.0,100.0); es_values=(0.0,25.0,50.0,75.0,100.0); mana_values=(0.0,25.0,50.0,75.0,85.0,100.0)
    results=[]
    for hp in hp_values:
        for es in es_values:
            for mana in mana_values:
                name=f"hp{hp:g}_es{es:g}_mana{mana:g}".replace(".","p")+".png"
                results.append(write_hud_frame(output_dir/name,hp,es,mana,config))
    manifest={"renderer":"tools/hud_lab/render_hp_es.py","note":"Synthetic full HUD matrix; not independently captured game frames.","hp_values":list(hp_values),"es_values":list(es_values),"mana_values":list(mana_values),"frame_count":len(results),"config":asdict(config),"frames":results}
    (output_dir/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    return results


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render a first-pass transparent HP/ES HUD bar.")
    parser.add_argument("--hp", type=float, help="HP percentage, 0..100")
    parser.add_argument("--es", type=float, default=0.0, help="ES percentage, 0..100")
    parser.add_argument("--mana", type=float, default=100.0, help="Mana percentage, 0..100")
    parser.add_argument("--hud", action="store_true", help="Render stacked HP/ES + Mana HUD")
    parser.add_argument("--out", type=Path, help="Output PNG path for a single frame")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--batch", action="store_true",
        help="Generate the four current reference states under lab_data/synthetic/basic",
    )
    group.add_argument(
        "--matrix", action="store_true",
        help="Generate a 6×5 HP/ES matrix under lab_data/synthetic/complex/hp_es_matrix",
    )
    args = parser.parse_args(argv)
    config = RendererConfig()
    if args.batch or args.matrix:
        root = Path(__file__).resolve().parents[2]
        if args.matrix:
            out_dir = root / "lab_data" / "synthetic" / "complex" / "hp_es_matrix"
            items = render_matrix(out_dir, config)
        else:
            out_dir = root / "lab_data" / "synthetic" / "basic"
            items = render_reference_set(out_dir, config)
        for item in items:
            print(f"{item['file']}: HP={item['hp_percent']:.2f}% ES={item['es_percent']:.2f}%")
        return 0
    if args.hp is None or args.out is None:
        parser.error("provide --hp and --out, or use --batch")
    item = (write_hud_frame(args.out,args.hp,args.es,args.mana,config) if args.hud else write_frame(args.out,args.hp,args.es,config))
    print(json.dumps(item, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
