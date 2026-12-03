"""Controlled occlusion cases for the isolated HUD visual lab.

This module records detector outcomes; it deliberately defines no pass/fail
policy based on overlap area or percentage.
"""
from __future__ import annotations

import argparse
import json
import struct
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from numpy.typing import NDArray

from .detector import DetectorConfig, detect_hud
from .render_hp_es import RendererConfig, encode_png_rgba, render_hud


@dataclass(frozen=True)
class OcclusionCase:
    case_id: str
    bar: str
    location: str
    shape: str
    x: int
    y: int
    width: int
    height: int
    mask_pixels: int
    body_overlap_pixels: int
    body_overlap_percent: float
    mask_area_as_body_percent: float
    outer_geometry_percent: float


SHAPES = (
    ("pixel_1", 1, 1),
    ("line_2h", 2, 1),
    ("line_2v", 1, 2),
    ("block_4", 2, 2),
    ("line_4v", 1, 4),
    ("line_5h", 5, 1),
    ("line_5v", 1, 5),
    ("block_6", 3, 2),
)


def _clamp_rect(x, y, width, height, bounds):
    x0, y0, x1, y1 = bounds
    width = min(width, x1 - x0)
    height = min(height, y1 - y0)
    x = max(x0, min(x, x1 - width))
    y = max(y0, min(y, y1 - height))
    return x, y, width, height


def _make_case(bar, location, shape_name, width, height, center, align, outer, body):
    ox0, oy0, ox1, oy1 = outer
    bx0, by0, bx1, by1 = body
    cx, cy = center
    x = ox0 if align[0] == "left" else ox1 - width if align[0] == "right" else cx - width // 2
    y = oy0 if align[1] == "top" else oy1 - height if align[1] == "bottom" else cy - height // 2
    x, y, width, height = _clamp_rect(x, y, width, height, outer)
    ix0, iy0 = max(x, bx0), max(y, by0)
    ix1, iy1 = min(x + width, bx1), min(y + height, by1)
    body_overlap = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    body_area = (bx1 - bx0) * (by1 - by0)
    outer_area = (ox1 - ox0) * (oy1 - oy0)
    return OcclusionCase(
        case_id=f"{bar}__{location}__{shape_name}",
        bar=bar,
        location=location,
        shape=shape_name,
        x=x,
        y=y,
        width=width,
        height=height,
        mask_pixels=width * height,
        body_overlap_pixels=body_overlap,
        body_overlap_percent=round(body_overlap / body_area * 100.0, 4),
        mask_area_as_body_percent=round(width * height / body_area * 100.0, 4),
        outer_geometry_percent=round(width * height / outer_area * 100.0, 4),
    )


def _decode_renderer_png(png: bytes) -> NDArray[np.uint8]:
    """Decode renderer PNG (RGBA, filter type 0) without extra dependencies."""
    pos, compressed = 8, bytearray()
    while pos < len(png):
        size = struct.unpack(">I", png[pos:pos + 4])[0]
        kind = png[pos + 4:pos + 8]
        payload = png[pos + 8:pos + 8 + size]
        pos += size + 12
        if kind == b"IDAT":
            compressed.extend(payload)
        elif kind == b"IEND":
            break
    width, height = struct.unpack(">II", png[16:24])
    raw = zlib.decompress(bytes(compressed))
    stride = width * 4
    rgba = np.empty((height, width, 4), dtype=np.uint8)
    for row in range(height):
        offset = row * (stride + 1)
        if raw[offset] != 0:
            raise ValueError("Renderer PNG must use filter type 0")
        rgba[row] = np.frombuffer(
            raw[offset + 1:offset + 1 + stride], dtype=np.uint8
        ).reshape(width, 4)
    return rgba


def render_rgb_hud(hp: float, es: float, mana: float, config: RendererConfig):
    _, _, png = render_hud(hp, es, mana, config)
    return _decode_renderer_png(png)[:, :, :3].copy()


OCCLUDER_STYLES = (
    "magenta", "sandy_flat", "dark_brown_flat", "charcoal_flat",
    "hp_green_flat", "mana_blue_flat", "sandy_texture", "muted_texture",
    "soft_tint", "palette_confuser",
)


def _make_occluder_patch(
    source: NDArray,
    case: OcclusionCase,
    style: str,
    renderer_offset: tuple[int, int] = (0, 0),
) -> NDArray[np.uint8]:
    """Build deterministic masks with both obvious and palette-like appearance."""
    height, width = case.height, case.width
    yy, xx = np.indices((height, width))
    if style == "magenta":
        return np.full((height, width, 3), (255, 0, 255), dtype=np.uint8)
    if style == "sandy_flat":
        return np.full((height, width, 3), (174, 146, 111), dtype=np.uint8)
    if style == "dark_brown_flat":
        return np.full((height, width, 3), (43, 28, 21), dtype=np.uint8)
    if style == "charcoal_flat":
        return np.full((height, width, 3), (66, 67, 69), dtype=np.uint8)
    if style == "hp_green_flat":
        return np.full((height, width, 3), (42, 111, 48), dtype=np.uint8)
    if style == "mana_blue_flat":
        return np.full((height, width, 3), (28, 73, 178), dtype=np.uint8)
    if style == "sandy_texture":
        base = np.asarray((174, 146, 111), dtype=np.int16)
        grain = ((xx * 17 + yy * 31 + case.x * 7 + case.y * 11) % 13 - 6) * 2
        patch = base[None, None, :] + grain[:, :, None]
    elif style == "muted_texture":
        base = np.asarray((76, 67, 58), dtype=np.int16)
        grain = ((xx * 11 + yy * 19 + case.x * 3 + case.y * 5) % 9 - 4) * 2
        patch = base[None, None, :] + grain[:, :, None]
    elif style == "soft_tint":
        original = np.asarray(source[case.y:case.y + height, case.x:case.x + width, :3], dtype=np.int16)
        grain = (xx * 5 + yy * 3 + case.x + case.y) % 5 - 2
        shift = np.asarray((13, -9, 8), dtype=np.int16)
        patch = original + shift[None, None, :] + grain[:, :, None]
    elif style == "palette_confuser":
        renderer = RendererConfig()
        patch = np.empty((height, width, 3), dtype=np.int16)
        hp_state_swap = (2, 3, 0, 1)
        for py in range(height):
            for px in range(width):
                gx, gy = case.x + px, case.y + py
                canvas_x = gx - renderer_offset[0]
                canvas_y = gy - renderer_offset[1]
                original = np.asarray(source[gy, gx, :3], dtype=np.int16)
                if (
                    case.bar == "hp_es"
                    and renderer.body_y <= canvas_y < renderer.body_y + renderer.body_height
                    and renderer.body_x <= canvas_x < renderer.body_x + renderer.body_width
                ):
                    row = canvas_y - renderer.body_y
                    palette = np.asarray((
                        renderer.es_over_hp_rows[row],
                        renderer.hp_rows[row],
                        renderer.es_over_empty_rows[row],
                        renderer.empty_rows[row],
                    ), dtype=np.int16)
                    state = int(np.abs(palette - original[None, :]).mean(axis=1).argmin())
                    patch[py, px] = palette[hp_state_swap[state]]
                elif (
                    case.bar == "mana"
                    and renderer.body_y + renderer.mana_y_offset <= canvas_y
                    < renderer.body_y + renderer.mana_y_offset + renderer.body_height
                    and renderer.body_x <= canvas_x < renderer.body_x + renderer.body_width
                ):
                    row = canvas_y - (renderer.body_y + renderer.mana_y_offset)
                    palette = np.asarray((
                        renderer.mana_rows[row],
                        renderer.mana_empty_rows[row],
                    ), dtype=np.int16)
                    state = int(np.abs(palette - original[None, :]).mean(axis=1).argmin())
                    patch[py, px] = palette[1 - state]
                else:
                    patch[py, px] = (43, 28, 21)
    else:
        raise ValueError(f"Unknown occluder style: {style}")
    return np.clip(patch, 0, 255).astype(np.uint8)


def apply_occlusion(
    image: NDArray,
    case: OcclusionCase,
    color: tuple[int, int, int] | None = None,
    *,
    style: str = "magenta",
    renderer_offset: tuple[int, int] = (0, 0),
) -> NDArray[np.uint8]:
    """Paint a deterministic flat, textured, palette-like or low-contrast mask."""
    result = np.asarray(image).copy()
    if result.ndim != 3 or result.shape[2] < 3:
        raise ValueError("Expected an H×W×3/4 image")
    h, w = result.shape[:2]
    if case.x < 0 or case.y < 0 or case.x + case.width > w or case.y + case.height > h:
        raise ValueError(f"Occlusion rectangle is outside the image: {case.case_id}")
    if color is not None:
        patch = np.full((case.height, case.width, 3), color, dtype=np.uint8)
    else:
        patch = _make_occluder_patch(result, case, style, renderer_offset)
    result[case.y:case.y + case.height, case.x:case.x + case.width, :3] = patch
    return result


def build_occlusion_cases(
    hp_percent: float,
    es_percent: float,
    mana_percent: float,
    config: RendererConfig = RendererConfig(),
) -> list[OcclusionCase]:
    """Build cases across the body, fill boundaries and all structural edges."""
    hp_px = _fill_pixels(hp_percent, config.body_width)
    es_px = _fill_pixels(es_percent, config.body_width)
    mana_px = _fill_pixels(mana_percent, config.body_width)
    sx0, sx1 = config.side_left_x, config.side_right_x + 2
    body_x0, body_x1 = config.body_x, config.body_x + config.body_width
    body_h = config.body_height
    hp_y0 = config.body_y
    hp_y1 = hp_y0 + body_h
    hp_top, hp_bottom = config.top_y, config.bottom_y
    hp_shadow = config.bottom_shadow_y
    hp_outer_y1 = hp_shadow + 1 if config.draw_bottom_shadow else hp_bottom + 1
    hp_outer = (sx0, hp_top, sx1, hp_outer_y1)
    hp_body = (body_x0, hp_y0, body_x1, hp_y1)
    hp_center = (body_x0 + config.body_width // 2, hp_y0 + body_h // 2)

    mana_top = config.top_y + config.mana_y_offset
    mana_body_y0 = config.body_y + config.mana_y_offset
    mana_body_y1 = mana_body_y0 + body_h
    mana_bottom = config.bottom_y + config.mana_y_offset
    mana_outer = (sx0, mana_top, sx1, mana_bottom + 1)
    mana_body = (body_x0, mana_body_y0, body_x1, mana_body_y1)
    mana_center = (body_x0 + config.body_width // 2, mana_body_y0 + body_h // 2)

    hp_locations = [
        ("body_interior", hp_center),
        ("hp_fill_boundary", (body_x0 + min(hp_px, config.body_width - 1), hp_center[1])),
        ("es_fill_boundary", (body_x0 + min(es_px, config.body_width - 1), hp_center[1])),
        ("body_top_row", (hp_center[0], hp_y0)),
        ("body_bottom_row", (hp_center[0], hp_y1 - 1)),
        ("top_frame", (hp_center[0], hp_top)),
        ("bottom_frame", (hp_center[0], hp_bottom)),
        ("left_side", (sx0, hp_center[1])),
        ("right_side", (sx1 - 1, hp_center[1])),
        ("top_left_corner", (sx0, hp_top)),
        ("top_right_corner", (sx1 - 1, hp_top)),
        ("bottom_left_corner", (sx0, hp_bottom)),
        ("bottom_right_corner", (sx1 - 1, hp_bottom)),
    ]
    if config.draw_bottom_shadow:
        hp_locations.append(("bottom_shadow", (hp_center[0], hp_shadow)))

    mana_locations = [
        ("body_interior", mana_center),
        ("mana_fill_boundary", (body_x0 + min(mana_px, config.body_width - 1), mana_center[1])),
        ("body_top_row", (mana_center[0], mana_body_y0)),
        ("body_bottom_row", (mana_center[0], mana_body_y1 - 1)),
        ("top_frame", (mana_center[0], mana_top)),
        ("bottom_frame", (mana_center[0], mana_bottom)),
        ("left_side", (sx0, mana_center[1])),
        ("right_side", (sx1 - 1, mana_center[1])),
        ("top_left_corner", (sx0, mana_top)),
        ("top_right_corner", (sx1 - 1, mana_top)),
        ("bottom_left_corner", (sx0, mana_bottom)),
        ("bottom_right_corner", (sx1 - 1, mana_bottom)),
    ]

    cases = []
    for bar, locations, outer, body in (
        ("hp_es", hp_locations, hp_outer, hp_body),
        ("mana", mana_locations, mana_outer, mana_body),
    ):
        for location, center in locations:
            for shape_name, width, height in SHAPES:
                cases.append(_make_case(
                    bar, location, shape_name, width, height,
                    center, ("center", "center"), outer, body,
                ))
    return cases


def _fill_pixels(percent: float, width: int) -> int:
    return max(0, min(width, int(np.floor(width * float(percent) / 100.0 + 0.5))))


def evaluate_occlusion_cases(
    image: NDArray,
    cases: list[OcclusionCase],
    config: DetectorConfig = DetectorConfig(),
    styles: tuple[str, ...] = ("magenta",),
    true_hp_percent: float | None = None,
    true_es_percent: float | None = None,
    true_mana_percent: float | None = None,
    detection_fn: Callable | None = None,
    renderer_offset: tuple[int, int] = (0, 0),
) -> list[dict]:
    """Record detections and resource errors for each mask/style combination."""
    results = []
    width = config.renderer.body_width
    truths = {
        "hp": _fill_pixels(true_hp_percent, width) if true_hp_percent is not None else None,
        "es": _fill_pixels(true_es_percent, width) if true_es_percent is not None else None,
        "mana": _fill_pixels(true_mana_percent, width) if true_mana_percent is not None else None,
    }
    for case in cases:
        for style in styles:
            damaged = apply_occlusion(
                image, case, style=style, renderer_offset=renderer_offset
            )
            detection = (
                detect_hud(damaged, config)
                if detection_fn is None
                else detection_fn(damaged, config, case)
            )
            row = {
                **asdict(case),
                "occluder_style": style,
                "detected": detection.detected,
                "hp_percent": detection.hp_percent,
                "es_percent": detection.es_percent,
                "mana_percent": detection.mana_percent,
                "hp_pixels": detection.hp_pixels,
                "es_pixels": detection.es_pixels,
                "mana_pixels": detection.mana_pixels,
                "confidence": detection.confidence,
                "candidate_count": detection.candidate_count,
                "mean_absolute_error": detection.mean_absolute_error,
                "max_channel_error": detection.max_channel_error,
                "message": detection.message,
            }
            for resource in ("hp", "es", "mana"):
                measured = getattr(detection, f"{resource}_pixels")
                truth = truths[resource]
                error = None if not detection.detected or measured is None or truth is None else measured - truth
                row[f"{resource}_true_pixels"] = truth
                row[f"{resource}_pixel_error"] = error
                row[f"{resource}_absolute_pixel_error"] = None if error is None else abs(error)
            results.append(row)
    return results
def generate_occlusion_matrix(
    hp_percent: float,
    es_percent: float,
    mana_percent: float,
    output_dir: Path,
    config: RendererConfig = RendererConfig(),
    detector_config: DetectorConfig = DetectorConfig(),
    styles: tuple[str, ...] = OCCLUDER_STYLES,
) -> dict:
    unknown = set(styles) - set(OCCLUDER_STYLES)
    if unknown:
        raise ValueError(f"Unknown occluder styles: {sorted(unknown)}")
    if not styles:
        raise ValueError("At least one occluder style is required")
    output_dir.mkdir(parents=True, exist_ok=True)
    base = render_rgb_hud(hp_percent, es_percent, mana_percent, config)
    cases = build_occlusion_cases(hp_percent, es_percent, mana_percent, config)
    baseline = detect_hud(base, detector_config)
    results = evaluate_occlusion_cases(
        base, cases, detector_config, styles,
        hp_percent, es_percent, mana_percent,
    )
    case_by_id = {case.case_id: case for case in cases}

    for item in results:
        case = case_by_id[item["case_id"]]
        style = item["occluder_style"]
        damaged = apply_occlusion(base, case, style=style)
        rgba = np.concatenate(
            (damaged[:, :, :3], np.full((*damaged.shape[:2], 1), 255, dtype=np.uint8)),
            axis=2,
        )
        png = encode_png_rgba(
            damaged.shape[1], damaged.shape[0], bytearray(rgba.tobytes())
        )
        filename = f'{case.case_id}__{style}.png'
        (output_dir / filename).write_bytes(png)
        item["image_file"] = filename

    summary_by_style = {}
    for style in styles:
        rows = [row for row in results if row["occluder_style"] == style]
        accepted = [row for row in rows if row["detected"]]
        errors = [
            row[f"{resource}_absolute_pixel_error"]
            for row in accepted
            for resource in ("hp", "es", "mana")
            if row[f"{resource}_absolute_pixel_error"] is not None
        ]
        summary_by_style[style] = {
            "case_count": len(rows),
            "detected_count": len(accepted),
            "rejected_count": len(rows) - len(accepted),
            "accepted_with_any_pixel_error": sum(
                any((row[f"{resource}_absolute_pixel_error"] or 0) > 0
                    for resource in ("hp", "es", "mana"))
                for row in accepted
            ),
            "max_absolute_resource_pixel_error": max(errors, default=0),
            "mean_absolute_resource_pixel_error": (
                round(float(np.mean(errors)), 4) if errors else 0.0
            ),
        }

    detected = sum(bool(item["detected"]) for item in results)
    manifest = {
        "generator": "tools/hud_lab/occlusion.py",
        "note": "Experimental observations only; no overlap acceptance policy is encoded.",
        "base_state_percent": {
            "hp": hp_percent, "es": es_percent, "mana": mana_percent,
        },
        "baseline_detection": {
            "detected": baseline.detected,
            "hp_pixels": baseline.hp_pixels,
            "es_pixels": baseline.es_pixels,
            "mana_pixels": baseline.mana_pixels,
            "mean_absolute_error": baseline.mean_absolute_error,
            "max_channel_error": baseline.max_channel_error,
        },
        "occluder_styles": list(styles),
        "area_denominators": {
            "body": f"{config.body_width}x{config.body_height}",
            "outer_hp_geometry": [
                config.side_left_x, config.top_y, config.side_right_x + 2,
                config.bottom_shadow_y + 1 if config.draw_bottom_shadow else config.bottom_y + 1,
            ],
            "outer_mana_geometry": [
                config.side_left_x, config.top_y + config.mana_y_offset,
                config.side_right_x + 2, config.bottom_y + config.mana_y_offset + 1,
            ],
            "note": "body_overlap_percent counts only mask pixels intersecting the inner body; mask_area_as_body_percent uses the whole mask rectangle; outer_geometry_percent uses the complete outer bar envelope.",
        },
        "shape_definitions": [
            {"name": name, "width": width, "height": height,
             "pixels": width * height}
            for name, width, height in SHAPES
        ],
        "case_count": len(results),
        "detector_detected_count": detected,
        "detector_rejected_count": len(results) - detected,
        "summary_by_style": summary_by_style,
        "config": {
            "renderer": asdict(config),
            "detector": {
                "max_channel_delta": detector_config.max_channel_delta,
                "max_variable_corner_delta": detector_config.max_variable_corner_delta,
                "max_mean_absolute_error": detector_config.max_mean_absolute_error,
            },
        },
        "cases": results,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Generate an experimental HUD occlusion matrix.")
    parser.add_argument("--hp", type=float, default=72.0)
    parser.add_argument("--es", type=float, default=32.0)
    parser.add_argument("--mana", type=float, default=67.0)
    parser.add_argument("--out", type=Path, default=Path("lab_data/synthetic/occlusion/hp72_es32_mana67"))
    parser.add_argument(
        "--styles",
        default="all",
        help="Comma-separated occluder styles, or 'all' (default)",
    )
    args = parser.parse_args(argv)
    styles = OCCLUDER_STYLES if args.styles.strip().lower() == "all" else tuple(
        part.strip() for part in args.styles.split(",") if part.strip()
    )
    manifest = generate_occlusion_matrix(args.hp, args.es, args.mana, args.out, styles=styles)
    print(json.dumps({
        "output": str(args.out),
        "case_count": manifest["case_count"],
        "detected": manifest["detector_detected_count"],
        "rejected": manifest["detector_rejected_count"],
        "policy": "not specified; inspect observations in manifest.json",
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
