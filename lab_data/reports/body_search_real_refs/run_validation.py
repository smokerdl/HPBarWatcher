from pathlib import Path
import sys, json, time
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np
from tools.hud_lab.real_occlusion import decode_png
from tools.hud_lab.body_search import search_hud_by_bodies
rows = []
for index, path in enumerate(sorted((ROOT / "lab_data/reference/original").glob("*.png")), 1):
    image, _ = decode_png(path)
    image = image[:, :, :3]
    start = time.perf_counter()
    result = search_hud_by_bodies(image)
    elapsed = time.perf_counter() - start
    c = result.candidate
    rows.append({
        "index": index, "filename": path.name, "size": list(image.shape[1::-1]),
        "detected": result.detected, "candidate_count": result.candidate_count,
        "position": None if c is None else [c.hud_x,c.hud_y],
        "pixels": None if c is None else [c.hp_pixels,c.es_pixels,c.mana_pixels],
        "mean_error": None if c is None else round(c.mean_error,6),
        "max_error": None if c is None else c.max_error,
        "margin": None if result.score_margin is None else round(result.score_margin,6),
        "top_scores": result.candidate_scores[:10],
        "seconds": round(elapsed,4), "message": result.message,
    })
    (ROOT / "lab_data/reports/body_search_real_refs/progress.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding="utf-8")
(ROOT / "lab_data/reports/body_search_real_refs/summary.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding="utf-8")