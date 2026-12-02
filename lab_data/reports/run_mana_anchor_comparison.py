from __future__ import annotations
import json, sys
from pathlib import Path
from dataclasses import replace
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.hud_lab.real_occlusion import decode_png
from tools.hud_lab.body_search_branch_compare import search_hud_by_bodies
from tools.hud_lab.mana_anchor_search import search_hud_by_mana_anchor
from tools.hud_lab.occlusion import build_occlusion_cases, apply_occlusion
from tools.hud_lab.detector import DetectorConfig

REF_DIR = ROOT / "lab_data" / "reference" / "original"
CONFIG = DetectorConfig()
R = CONFIG.renderer

def view(result):
    c = getattr(result, "candidate", None)
    if not result.detected or c is None:
        return {"detected": False, "candidate_count": int(result.candidate_count),
                "xy": None, "pixels": None, "message": result.message,
                "score_margin": result.score_margin}
    return {"detected": True, "candidate_count": int(result.candidate_count),
            "xy": [int(c.hud_x), int(c.hud_y)],
            "pixels": [int(c.hp_pixels), int(c.es_pixels), int(c.mana_pixels)],
            "message": result.message, "score_margin": result.score_margin}

def evaluate(result, expected_xy, expected_pixels):
    v = view(result)
    if not v["detected"]:
        return {"status": "rejected", **v}
    status = "correct" if v["xy"] == expected_xy and v["pixels"] == expected_pixels else "wrong_accept"
    return {"status": status, **v}

def summarize(rows):
    out = {}
    for algorithm, key in (("old_joint", "old"), ("mana_anchor", "mana_anchor")):
        vals = [row[key]["status"] for row in rows]
        out[algorithm] = {"tested": len(rows),
                          "detected": sum(v != "rejected" for v in vals),
                          "correct": sum(v == "correct" for v in vals),
                          "rejected": sum(v == "rejected" for v in vals),
                          "wrong_accept": sum(v == "wrong_accept" for v in vals)}
    return out

rows = []
all_pngs = sorted(REF_DIR.glob("*.png"))

# Nine clean original reference crops.
for path in all_pngs:
    rgba, _ = decode_png(path)
    rgb = rgba[:, :, :3]
    old = search_hud_by_bodies(rgb, CONFIG)
    new = search_hud_by_mana_anchor(rgb, CONFIG)
    if old.detected and old.candidate is not None:
        xy = [old.candidate.hud_x, old.candidate.hud_y]
        px = [old.candidate.hp_pixels, old.candidate.es_pixels, old.candidate.mana_pixels]
        old_eval, new_eval = evaluate(old, xy, px), evaluate(new, xy, px)
    else:
        xy = px = None
        old_eval, new_eval = {"status": "rejected", **view(old)}, {"status": "rejected", **view(new)}
    rows.append({"suite": "clean_original", "file": path.name,
                 "image_size": [int(rgb.shape[1]), int(rgb.shape[0])],
                 "expected_xy": xy, "expected_pixels": px,
                 "old": old_eval, "mana_anchor": new_eval})

# Eighteen clean movement variants: all nine references at two ROI offsets.
for path in all_pngs:
    rgba, _ = decode_png(path)
    crop = rgba[:, :, :3]
    baseline = search_hud_by_bodies(crop, CONFIG)
    if not baseline.detected or baseline.candidate is None:
        continue
    c = baseline.candidate
    h, w = crop.shape[:2]
    base_xy = [c.hud_x, c.hud_y]
    base_px = [c.hp_pixels, c.es_pixels, c.mana_pixels]
    for ix, iy in ((0, 0), (35, 30)):
        canvas = np.full((100, 180, 3), (66, 67, 69), dtype=np.uint8)
        canvas[iy:iy+h, ix:ix+w, :] = crop
        xy = [base_xy[0]+ix, base_xy[1]+iy]
        old, new = search_hud_by_bodies(canvas, CONFIG), search_hud_by_mana_anchor(canvas, CONFIG)
        rows.append({"suite": "moving_clean", "file": path.name, "insert": [ix, iy],
                     "expected_xy": xy, "expected_pixels": base_px,
                     "old": evaluate(old, xy, base_px), "mana_anchor": evaluate(new, xy, base_px)})

# Recreate the prior 12-case HP/ES left-edge test.
for path in all_pngs[:6]:
    rgba, _ = decode_png(path)
    crop = rgba[:, :, :3]
    baseline = search_hud_by_bodies(crop, CONFIG)
    if not baseline.detected or baseline.candidate is None:
        continue
    c = baseline.candidate
    h, w = crop.shape[:2]
    offset = (c.hud_x-R.side_left_x, c.hud_y-R.top_y)
    cases = build_occlusion_cases(c.hp_pixels/R.body_width*100, c.es_pixels/R.body_width*100,
                                  c.mana_pixels/R.body_width*100, R)
    case = next(z for z in cases if z.bar == "hp_es" and z.location == "left_side" and z.shape == "block_6")
    px = [c.hp_pixels, c.es_pixels, c.mana_pixels]
    for ix, iy in ((0, 0), (35, 30)):
        canvas = np.full((100, 180, 3), (66, 67, 69), dtype=np.uint8)
        canvas[iy:iy+h, ix:ix+w, :] = crop
        shifted = replace(case, x=case.x+offset[0]+ix, y=case.y+offset[1]+iy)
        damaged = apply_occlusion(canvas, shifted, style="sandy_texture",
                                  renderer_offset=(offset[0]+ix, offset[1]+iy))
        xy = [c.hud_x+ix, c.hud_y+iy]
        old, new = search_hud_by_bodies(damaged, CONFIG), search_hud_by_mana_anchor(damaged, CONFIG)
        rows.append({"suite": "hp_es_left_edge_sandy_block_6", "file": path.name, "insert": [ix, iy],
                     "mask": {"x": shifted.x, "y": shifted.y, "width": shifted.width,
                              "height": shifted.height, "bar": case.bar,
                              "location": case.location, "shape": case.shape},
                     "expected_xy": xy, "expected_pixels": px,
                     "old": evaluate(old, xy, px), "mana_anchor": evaluate(new, xy, px)})

# Test the same kind of occlusion on Mana, the proposed coordinate anchor.
for path in all_pngs[:6]:
    rgba, _ = decode_png(path)
    crop = rgba[:, :, :3]
    baseline = search_hud_by_bodies(crop, CONFIG)
    if not baseline.detected or baseline.candidate is None:
        continue
    c = baseline.candidate
    h, w = crop.shape[:2]
    offset = (c.hud_x-R.side_left_x, c.hud_y-R.top_y)
    cases = build_occlusion_cases(c.hp_pixels/R.body_width*100, c.es_pixels/R.body_width*100,
                                  c.mana_pixels/R.body_width*100, R)
    case = next(z for z in cases if z.bar == "mana" and z.location == "left_side" and z.shape == "block_6")
    px = [c.hp_pixels, c.es_pixels, c.mana_pixels]
    for ix, iy in ((0, 0), (35, 30)):
        canvas = np.full((100, 180, 3), (66, 67, 69), dtype=np.uint8)
        canvas[iy:iy+h, ix:ix+w, :] = crop
        shifted = replace(case, x=case.x+offset[0]+ix, y=case.y+offset[1]+iy)
        damaged = apply_occlusion(canvas, shifted, style="sandy_texture",
                                  renderer_offset=(offset[0]+ix, offset[1]+iy))
        xy = [c.hud_x+ix, c.hud_y+iy]
        old, new = search_hud_by_bodies(damaged, CONFIG), search_hud_by_mana_anchor(damaged, CONFIG)
        rows.append({"suite": "mana_left_edge_sandy_block_6", "file": path.name, "insert": [ix, iy],
                     "mask": {"x": shifted.x, "y": shifted.y, "width": shifted.width,
                              "height": shifted.height, "bar": case.bar,
                              "location": case.location, "shape": case.shape},
                     "expected_xy": xy, "expected_pixels": px,
                     "old": evaluate(old, xy, px), "mana_anchor": evaluate(new, xy, px)})

suites = {}
for suite in sorted({r["suite"] for r in rows}):
    suites[suite] = summarize([r for r in rows if r["suite"] == suite])
report = {
    "purpose": "Side-by-side comparison: prior joint body search vs Mana-only coordinate anchor.",
    "old_algorithm": "feature/hud-body-search body_search.py, independent component alignment",
    "new_algorithm": "Mana-only global scan; HP/ES checked only at Mana-derived position",
    "thresholds": {"max_channel_delta": CONFIG.max_channel_delta,
                   "max_mean_absolute_error": CONFIG.max_mean_absolute_error,
                   "ambiguity_margin": 0.10},
    "summary": {"test_count": len(rows), "suites": suites},
    "rows": rows,
}
out_path = ROOT / "lab_data" / "reports" / "mana_anchor_comparison_strict.json"
out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({"test_count": len(rows), "suites": suites, "report": str(out_path)},
                 ensure_ascii=False, indent=2))
