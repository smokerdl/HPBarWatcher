from pathlib import Path
from dataclasses import replace
import sys, json
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np
from tools.hud_lab.real_occlusion import decode_png
from tools.hud_lab.occlusion import build_occlusion_cases, apply_occlusion
from tools.hud_lab.occlusion import OCCLUDER_STYLES
from tools.hud_lab.body_search import search_hud_by_bodies, _validate_body_pair
from tools.hud_lab.detector import DetectorConfig

cfg = DetectorConfig()
renderer = cfg.renderer
refs = sorted((ROOT / "lab_data/reference/original").glob("*.png"))[:6]
locations = {"body_interior","hp_fill_boundary","es_fill_boundary","mana_fill_boundary","top_frame","left_side"}
shapes = {"pixel_1","line_2v","line_5v","line_5h","block_6"}
styles = ("magenta","sandy_texture","dark_brown_flat","mana_blue_flat","palette_confuser","soft_tint")
full_keys = {
    ("top_frame","pixel_1","magenta"),
    ("left_side","block_6","sandy_texture"),
    ("body_interior","block_6","magenta"),
    ("hp_fill_boundary","line_5v","palette_confuser"),
    ("mana_fill_boundary","line_5v","palette_confuser"),
}
summary = {
    "method": "stratified real-background sample; local body-pair validation plus selected full-search checks",
    "selection": {"locations":sorted(locations),"shapes":sorted(shapes),"styles":list(styles)},
    "images": [], "by_style": {}, "totals": {
        "cases":0,"body_overlap_cases":0,"body_overlap_rejected":0,
        "body_overlap_accepted_correct":0,"body_overlap_accepted_wrong":0,
        "outside_body_accepted_correct":0,"outside_body_rejected":0
    }, "full_search_samples": [], "anomalies": []
}
for style in styles:
    summary["by_style"][style] = {
        "cases":0,"body_overlap_cases":0,"overlap_rejected":0,
        "overlap_accepted_correct":0,"overlap_accepted_wrong":0,
        "outside_body_accepted_correct":0,"outside_body_rejected":0
    }

for path in refs:
    rgba, _ = decode_png(path)
    rgb = rgba[:,:,:3]
    baseline = search_hud_by_bodies(rgb)
    if not baseline.detected or baseline.candidate is None:
        summary["images"].append({"file":path.name,"baseline_detected":False,"message":baseline.message})
        continue
    base = baseline.candidate
    truth = {"hp":base.hp_pixels,"es":base.es_pixels,"mana":base.mana_pixels}
    offset = (base.hud_x-renderer.side_left_x,base.hud_y-renderer.top_y)
    cases = build_occlusion_cases(*(truth[k]/renderer.body_width*100.0 for k in ("hp","es","mana")),renderer)
    cases = [c for c in cases if c.location in locations and c.shape in shapes]
    summary["images"].append({
        "file":path.name,"baseline_detected":True,"position":[base.hud_x,base.hud_y],
        "body_origin":[base.body_x,base.body_y],"truth_pixels":truth,
        "offset":list(offset),"selected_cases":len(cases)
    })
    for case in cases:
        shifted = replace(case,x=case.x+offset[0],y=case.y+offset[1])
        overlap = shifted.body_overlap_pixels > 0
        for style in styles:
            damaged = apply_occlusion(rgb,shifted,style=style,renderer_offset=offset)
            measured = _validate_body_pair(damaged.astype(np.int16,copy=False),base.body_x,base.body_y,cfg)
            stat = summary["by_style"][style]
            stat["cases"] += 1
            summary["totals"]["cases"] += 1
            if overlap:
                stat["body_overlap_cases"] += 1
                summary["totals"]["body_overlap_cases"] += 1
            if measured is None:
                key = "overlap_rejected" if overlap else "outside_body_rejected"
                stat[key] += 1
                total_key = "body_overlap_rejected" if overlap else "outside_body_rejected"
                summary["totals"][total_key] += 1
            else:
                errors = {k:getattr(measured,f"{k}_pixels")-truth[k] for k in truth}
                wrong = any(v != 0 for v in errors.values())
                if overlap:
                    key = "overlap_accepted_wrong" if wrong else "overlap_accepted_correct"
                    stat[key] += 1
                    total_key = "body_overlap_accepted_wrong" if wrong else "body_overlap_accepted_correct"
                    summary["totals"][total_key] += 1
                elif wrong:
                    if len(summary["anomalies"]) < 80:
                        summary["anomalies"].append({"file":path.name,"case":shifted.case_id,"style":style,"errors":errors,"unexpected":"outside-body resource change"})
                else:
                    stat["outside_body_accepted_correct"] += 1
                    summary["totals"]["outside_body_accepted_correct"] += 1

            key = (case.location,case.shape,style)
            if key in full_keys:
                full = search_hud_by_bodies(damaged)
                fc = full.candidate
                summary["full_search_samples"].append({
                    "file":path.name,"case":shifted.case_id,"style":style,
                    "body_overlap":shifted.body_overlap_pixels,
                    "detected":full.detected,"candidate_count":full.candidate_count,
                    "position":None if fc is None else [fc.hud_x,fc.hud_y],
                    "pixels":None if fc is None else [fc.hp_pixels,fc.es_pixels,fc.mana_pixels],
                    "score_margin":full.score_margin,"message":full.message
                })

out = ROOT / "lab_data/reports/body_search_occlusion_validation/summary.json"
out.write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps({"images":summary["images"],"totals":summary["totals"],
                  "by_style":summary["by_style"],"full_search_samples":summary["full_search_samples"],
                  "anomalies":summary["anomalies"],"report":str(out)},ensure_ascii=False,indent=2))
