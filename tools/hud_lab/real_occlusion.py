"""Occlusion matrix over the six original screenshot crops."""
from __future__ import annotations

import argparse
import json
import struct
import zlib
from dataclasses import replace
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .detector import (
    DetectorConfig,
    HudDetection,
    _evaluate_candidate,
    detect_hud,
)
from .occlusion import (
    OCCLUDER_STYLES,
    OcclusionCase,
    build_occlusion_cases,
    evaluate_occlusion_cases,
)


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    distances = (abs(p-a), abs(p-b), abs(p-c))
    return (a, b, c)[distances.index(min(distances))]


def decode_png(path: Path) -> tuple[NDArray[np.uint8], dict]:
    """Decode 8-bit, non-interlaced RGB/RGBA PNG without third-party packages."""
    data = path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Not a PNG file: {path}")
    pos, compressed, ihdr = 8, bytearray(), None
    while pos < len(data):
        if pos + 8 > len(data):
            raise ValueError(f"Truncated PNG chunk header: {path}")
        size = struct.unpack(">I", data[pos:pos+4])[0]
        kind = data[pos+4:pos+8]
        end = pos + 8 + size
        if end + 4 > len(data):
            raise ValueError(f"Truncated PNG chunk: {path}")
        payload = data[pos+8:end]
        pos = end + 4
        if kind == b"IHDR":
            ihdr = struct.unpack(">IIBBBBB", payload)
        elif kind == b"IDAT":
            compressed.extend(payload)
        elif kind == b"IEND":
            break
    if ihdr is None:
        raise ValueError(f"PNG has no IHDR: {path}")
    width, height, depth, color_type, compression, filtering, interlace = ihdr
    if depth != 8 or color_type not in (2, 6) or compression != 0 or filtering != 0 or interlace != 0:
        raise ValueError(f"Unsupported PNG format in {path.name}: {ihdr}")
    channels = 3 if color_type == 2 else 4
    bpp, stride = channels, width * channels
    raw = zlib.decompress(bytes(compressed))
    if len(raw) != height * (stride + 1):
        raise ValueError(f"Unexpected decompressed PNG size: {path}")
    image = np.empty((height, width, channels), dtype=np.uint8)
    previous = np.zeros(stride, dtype=np.uint8)
    filter_counts: dict[int, int] = {}
    for y in range(height):
        offset = y * (stride + 1)
        filter_type = raw[offset]
        source = np.frombuffer(raw[offset+1:offset+1+stride], dtype=np.uint8).astype(np.int32)
        filter_counts[filter_type] = filter_counts.get(filter_type, 0) + 1
        decoded = np.empty(stride, dtype=np.int32)
        for i in range(stride):
            left = int(decoded[i-bpp]) if i >= bpp else 0
            up = int(previous[i])
            upper_left = int(previous[i-bpp]) if i >= bpp else 0
            if filter_type == 0:
                predictor = 0
            elif filter_type == 1:
                predictor = left
            elif filter_type == 2:
                predictor = up
            elif filter_type == 3:
                predictor = (left + up) // 2
            elif filter_type == 4:
                predictor = _paeth(left, up, upper_left)
            else:
                raise ValueError(f"Unsupported PNG filter {filter_type}: {path}")
            decoded[i] = (int(source[i]) + predictor) & 255
        row = decoded.astype(np.uint8)
        image[y] = row.reshape(width, channels)
        previous = row
    return image, {
        "width": width, "height": height, "bit_depth": depth,
        "color_type": color_type, "filter_counts": filter_counts,
    }


def detect_hud_after_mask(
    rgb: NDArray,
    baseline: HudDetection,
    case: OcclusionCase,
    config: DetectorConfig,
) -> HudDetection:
    """Revalidate a known single HUD after one local mask without rescanning the crop.

    The untouched baseline had exactly one complete candidate. A new anchor
    candidate can only appear where one of its two top-left anchor pixels
    intersects the changed rectangle. The original anchor is always checked
    independently. Every candidate still goes through the full geometry,
    five-row consistency and palette validation in _evaluate_candidate.
    """
    if baseline.x is None or baseline.y is None:
        return HudDetection(False, message="Baseline HUD position is unavailable")

    image = np.asarray(rgb)
    if image.ndim != 3 or image.shape[2] < 3 or image.size == 0:
        return HudDetection(False, message="Неверный формат изображения")
    image = image[:, :, :3].astype(np.int16, copy=False)

    r = config.renderer
    height, width = image.shape[:2]
    outer_width = r.side_right_x - r.side_left_x + 2
    required_height = r.bottom_y - r.top_y + r.mana_y_offset + 1
    max_x, max_y = width - outer_width, height - required_height
    if max_x < 0 or max_y < 0:
        return HudDetection(False, message="Изображение меньше полной геометрии HUD")

    candidates = []
    original_position = (baseline.x, baseline.y)
    original_candidate = _evaluate_candidate(image, baseline.x, baseline.y, config)
    if original_candidate is not None:
        candidates.append(original_candidate)

    # Candidate anchors are (pixel at x,y) + (pixel at x+1,y).
    # If the mask is [x0,x1) × [y0,y1), only these starts can be affected.
    min_candidate_x = max(0, case.x - 1)
    max_candidate_x = min(max_x, case.x + case.width - 1)
    min_candidate_y = max(0, case.y)
    max_candidate_y = min(max_y, case.y + case.height - 1)
    anchor_a = np.asarray(r.top_left_corner[0], dtype=np.int16)
    anchor_b = np.asarray(r.top_left_corner[1], dtype=np.int16)

    for candidate_y in range(min_candidate_y, max_candidate_y + 1):
        for candidate_x in range(min_candidate_x, max_candidate_x + 1):
            if (candidate_x, candidate_y) == original_position:
                continue
            if np.abs(image[candidate_y, candidate_x] - anchor_a).max() > config.max_channel_delta:
                continue
            if np.abs(image[candidate_y, candidate_x + 1] - anchor_b).max() > config.max_channel_delta:
                continue
            found = _evaluate_candidate(image, candidate_x, candidate_y, config)
            if found is not None:
                candidates.append(found)

    if not candidates:
        return HudDetection(False, message="Полная геометрия HP/ES + Mana не прошла проверку")
    if len(candidates) != 1:
        return HudDetection(
            False,
            candidate_count=len(candidates),
            message=f"Кадр неоднозначен: допустимых HUD-кандидатов — {len(candidates)}",
        )

    candidate = candidates[0]
    confidence = max(
        0.0,
        min(1.0, 1.0 - candidate.mean_error / config.max_mean_absolute_error),
    )
    return HudDetection(
        detected=True,
        hp_percent=round(candidate.hp_pixels / r.body_width * 100.0, 1),
        es_percent=round(candidate.es_pixels / r.body_width * 100.0, 1),
        mana_percent=round(candidate.mana_pixels / r.body_width * 100.0, 1),
        hp_pixels=candidate.hp_pixels,
        es_pixels=candidate.es_pixels,
        mana_pixels=candidate.mana_pixels,
        x=candidate.x,
        y=candidate.y,
        confidence=round(confidence, 3),
        candidate_count=1,
        mean_absolute_error=round(candidate.mean_error, 3),
        max_channel_error=candidate.max_error,
        message="Полная геометрия HUD подтверждена",
    )


def _summarize(results: list[dict], styles: tuple[str, ...]) -> dict:

    summary = {}
    for style in styles:
        rows = [r for r in results if r["occluder_style"] == style]
        accepted = [r for r in rows if r["detected"]]
        errors = [
            r for r in accepted
            if any((r[f"{name}_absolute_pixel_error"] or 0) > 0
                   for name in ("hp", "es", "mana"))
        ]
        summary[style] = {
            "case_count": len(rows),
            "detected_count": len(accepted),
            "rejected_count": len(rows) - len(accepted),
            "accepted_with_any_pixel_error": len(errors),
            "max_absolute_resource_pixel_error": max(
                (r[f"{name}_absolute_pixel_error"] or 0
                 for r in accepted for name in ("hp", "es", "mana")),
                default=0,
            ),
        }
    return summary


def generate_real_occlusion_matrix(
    image_path: Path,
    output_root: Path,
    detector_config: DetectorConfig = DetectorConfig(),
    styles: tuple[str, ...] = OCCLUDER_STYLES,
) -> dict:
    """Overlay masks on one original crop, keeping its background and texture."""
    unknown = set(styles) - set(OCCLUDER_STYLES)
    if unknown:
        raise ValueError(f"Unknown occluder styles: {sorted(unknown)}")
    if not styles:
        raise ValueError("At least one occluder style is required")

    source = Path(image_path)
    original, png_info = decode_png(source)
    rgb = original[:, :, :3]
    baseline = detect_hud(rgb, detector_config)
    if not baseline.detected:
        raise ValueError(f"Baseline detection failed for {source.name}: {baseline.message}")
    if any(v is None for v in (baseline.x, baseline.y, baseline.hp_pixels,
                               baseline.es_pixels, baseline.mana_pixels)):
        raise ValueError(f"Baseline detector omitted required fields: {source.name}")

    renderer = detector_config.renderer
    hp_percent = baseline.hp_pixels / renderer.body_width * 100.0
    es_percent = baseline.es_pixels / renderer.body_width * 100.0
    mana_percent = baseline.mana_pixels / renderer.body_width * 100.0

    # Cases use renderer-canvas coordinates. Shift them by the located HUD's
    # displacement from the renderer anchor, not by the detector x/y directly.
    offset_x = baseline.x - renderer.side_left_x
    offset_y = baseline.y - renderer.top_y
    local_cases = build_occlusion_cases(
        hp_percent, es_percent, mana_percent, renderer
    )
    cases = [
        replace(c, x=c.x + offset_x, y=c.y + offset_y)
        for c in local_cases
    ]
    for case in cases:
        if (case.x < 0 or case.y < 0
                or case.x + case.width > rgb.shape[1]
                or case.y + case.height > rgb.shape[0]):
            raise ValueError(f"Translated case outside {source.name}: {case.case_id}")

    results = evaluate_occlusion_cases(
        rgb, cases, detector_config, styles,
        hp_percent, es_percent, mana_percent,
        detection_fn=lambda damaged, cfg, case: detect_hud_after_mask(
            damaged, baseline, case, cfg
        ),
        renderer_offset=(offset_x, offset_y),
    )
    output_dir = Path(output_root) / source.stem
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "generator": "tools/hud_lab/real_occlusion.py",
        "note": "Experimental observations over the original screenshot and real background; no overlap policy is encoded.",
        "source_image": str(source),
        "png": png_info,
        "baseline_detection": {
            "detected": baseline.detected,
            "origin": {"x": baseline.x, "y": baseline.y},
            "renderer_anchor": {
                "side_left_x": renderer.side_left_x, "top_y": renderer.top_y,
            },
            "translation_from_renderer_canvas": {"x": offset_x, "y": offset_y},
            "resource_pixels": {
                "hp": baseline.hp_pixels, "es": baseline.es_pixels,
                "mana": baseline.mana_pixels,
            },
            "resource_percent": {
                "hp": round(hp_percent, 4), "es": round(es_percent, 4),
                "mana": round(mana_percent, 4),
            },
            "confidence": baseline.confidence,
            "mean_absolute_error": baseline.mean_absolute_error,
            "max_channel_error": baseline.max_channel_error,
        },
        "occluder_styles": list(styles),
        "case_count": len(results),
        "detector_detected_count": sum(bool(r["detected"]) for r in results),
        "detector_rejected_count": sum(not bool(r["detected"]) for r in results),
        "summary_by_style": _summarize(results, styles),
        "cases": results,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run controlled occlusion cases on original HUD screenshot crops."
    )
    parser.add_argument("--image", type=Path, help="One original screenshot PNG")
    parser.add_argument("--all", action="store_true",
                        help="Process every PNG in lab_data/reference/original")
    parser.add_argument("--out", type=Path,
                        default=Path("lab_data/reports/real_background_occlusion"))
    parser.add_argument("--styles", default="all",
                        help="Comma-separated styles or 'all'")
    args = parser.parse_args(argv)
    if args.all == bool(args.image):
        parser.error("Choose exactly one of --all or --image")
    styles = (
        OCCLUDER_STYLES if args.styles.strip().lower() == "all"
        else tuple(part.strip() for part in args.styles.split(",") if part.strip())
    )
    images = (
        sorted(Path("lab_data/reference/original").glob("*.png"))
        if args.all else [args.image]
    )
    if not images:
        parser.error("No PNG files found")
    totals = {"images": 0, "cases": 0, "detected": 0, "rejected": 0}
    for image_path in images:
        manifest = generate_real_occlusion_matrix(image_path, args.out, styles=styles)
        totals["images"] += 1
        totals["cases"] += manifest["case_count"]
        totals["detected"] += manifest["detector_detected_count"]
        totals["rejected"] += manifest["detector_rejected_count"]
        print(json.dumps({
            "image": image_path.name,
            "manifest": str(args.out / image_path.stem / "manifest.json"),
            "case_count": manifest["case_count"],
            "detected": manifest["detector_detected_count"],
            "rejected": manifest["detector_rejected_count"],
        }, ensure_ascii=False))
    print(json.dumps(totals, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
