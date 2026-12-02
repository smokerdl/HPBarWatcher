from pathlib import Path
from dataclasses import replace
import json
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from tools.hud_lab.real_occlusion import decode_png
from tools.hud_lab.body_search_branch_test import search_hud_by_bodies
from tools.hud_lab.occlusion import build_occlusion_cases, apply_occlusion
from tools.hud_lab.detector import DetectorConfig

ROOT = Path(__file__).resolve().parents[3]
r = DetectorConfig().renderer
rows = []
for path in sorted((ROOT / "lab_data/reference/original").glob("*.png"))[:6]:
    rgba, _ = decode_png(path)
    crop = rgba[:, :, :3]
    base = search_hud_by_bodies(crop)
    if not base.detected or base.candidate is None:
        rows.append({"file": path.name, "baseline_detected": False, "message": base.message})
        continue
    c = base.candidate
    h, w = crop.shape[:2]
    offset = (c.hud_x-r.side_left_x, c.hud_y-r.top_y)
    cases = build_occlusion_cases(
        c.hp_pixels/r.body_width*100,
        c.es_pixels/r.body_width*100,
        c.mana_pixels/r.body_width*100,
        r,
    )
    case = next(z for z in cases if z.bar == "hp_es" and z.location == "left_side" and z.shape == "block_6")
    for x, y in ((0, 0), (35, 30)):
        canvas = np.full((100, 180, 3), (66, 67, 69), dtype=np.uint8)
        canvas[y:y+h, x:x+w] = crop
        normal = search_hud_by_bodies(canvas)
        shifted = replace(case, x=case.x+offset[0]+x, y=case.y+offset[1]+y)
        damaged = apply_occlusion(
            canvas, shifted, style="sandy_texture",
            renderer_offset=(offset[0]+x, offset[1]+y),
        )
        result = search_hud_by_bodies(damaged)
        candidate = result.candidate
        row = {
            "file": path.name,
            "insert": [x, y],
            "normal_detected": normal.detected,
            "expected_xy": [c.hud_x+x, c.hud_y+y],
            "normal_xy": None if normal.candidate is None else [normal.candidate.hud_x, normal.candidate.hud_y],
            "masked_detected": result.detected,
            "masked_candidate_count": result.candidate_count,
            "masked_xy": None if candidate is None else [candidate.hud_x, candidate.hud_y],
            "masked_pixels": None if candidate is None else [candidate.hp_pixels, candidate.es_pixels, candidate.mana_pixels],
            "rejected": not result.detected and candidate is None,
            "message": result.message,
        }
        rows.append(row)

masked = [row for row in rows if "masked_detected" in row]
report = {
    "total_rows": len(rows),
    "occlusion_cases": len(masked),
    "correctly_rejected": sum(row["rejected"] for row in masked),
    "not_rejected": [row for row in masked if not row["rejected"]],
    "rows": rows,
}
out = ROOT / "lab_data/reports/body_search_occlusion_validation/branch_algorithm_six_refs_left_edge.json"
out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({
    "total_rows": report["total_rows"],
    "occlusion_cases": report["occlusion_cases"],
    "correctly_rejected": report["correctly_rejected"],
    "not_rejected": report["not_rejected"],
    "report": str(out),
}, ensure_ascii=False, indent=2))
